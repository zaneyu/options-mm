"""Valuation at the ssvi reference, vectorised attribution and the daily P&L identity.

One valuation function, ``value``, is ``ledger.value_usd`` on arrays: ``S*coin + S*perp_contracts/perp_entry -
perp_contracts + sum qty * option_usd(F, K, T, sigma) * S/F``, with the intrinsic at T <= 0. It gives ``edge_ref``,
the step endpoints and settlement, all at the ``Mark`` of the event (``RefMarker``: the hour's ssvi fit, or the last
good one; the last F/S where the underlying is stale).

``step_vec`` is ``attribution.step`` term by term over the held instruments, the residual computed directly as A.
A held position at T1 <= 0 keeps sigma0 (ds = 0, as A's straddle at expiry) and is valued at its intrinsic; one at
T0 <= 0 raises, so an expiry must be settled before the next step.

The daily identity (costs positive, funding reported and not netted, as A):

    pnl = V_end - V_start = edge_ref + sum(TERMS) + settlement + basis
                            - fee_option - fee_hedge - slip_hedge - fee_delivery
"""

import math

import numpy as np
import pandas as pd
from volsurface import black76, costs, ledger
from volsurface.attribution import TERMS
from volsurface.ledger import YEAR_S

from optmm.book import VP, Book, HedgeExec, Mark, risk
from optmm.fill import Fill

__all__ = ["value", "step_vec", "DAILY_COLS", "Accountant"]

_SUMS = ("edge_ref", *TERMS, "settlement", "basis", "fee_option", "fee_hedge", "slip_hedge", "fee_delivery")
_COUNTS = ("n_fills", "n_maker", "n_crossed", "n_hedges")
SIG_FLOOR = 1e-6  # liquidation vol floor: Black-76 at a negative sigma is not a price
DAILY_COLS = ("day", "pnl", *_SUMS, "funding", *_COUNTS, "vega_b0", "vega_b1", "vega_b2", "gamma_usd")


def _unit_usd(F, K, T, sigma, kind) -> np.ndarray:
    """USD price per unit: Black-76 where T > 0, the intrinsic elsewhere (black76 is never called at T <= 0)."""
    out = np.where(kind == "C", np.maximum(F - K, 0.0), np.maximum(K - F, 0.0))
    for kd in ("C", "P"):
        m = (T > 0) & (kind == kd)
        if m.any():
            out[m] = black76.price_usd(F[m], K[m], T[m], sigma[m], kd)
    return out


def _perp_coin(book: Book) -> float:
    return book.perp_contracts / book.perp_entry if book.perp_contracts != 0 else 0.0


def value(book: Book, mk: Mark) -> float:
    """``ledger.value_usd`` of the book at ``mk`` (flat instruments skipped, whatever their mark)."""
    h = book.qty != 0
    if not h.any():
        return _value(book, mk.S, None, None, None)
    F = mk.F[h]
    return _value(book, mk.S, book.qty[h], _unit_usd(F, book.strike[h], mk.T[h], mk.sigma[h], book.kind[h]), F)


def _value(book: Book, S: float, q, unit, F) -> float:
    """``value`` from the held quantities ``q`` and their USD unit prices ``unit`` at forwards ``F`` (None: none
    held)."""
    v = S * book.coin_balance + S * _perp_coin(book) - book.perp_contracts
    if q is not None:
        v += np.sum(q * unit * S / F)
    return float(v)


def step_vec(book: Book, mk0: Mark, mk1: Mark) -> dict:
    """``attribution.step`` of the book held fixed from ``mk0`` to ``mk1``: the nine ``TERMS`` and ``total``."""
    h = book.qty != 0
    q, K, kind = book.qty[h], book.strike[h], book.kind[h]
    T0, T1 = mk0.T[h], mk1.T[h]
    if (T0 <= 0).any():
        names = [n for n, x in zip(np.asarray(book.names)[h], T0, strict=True) if x <= 0]
        raise ValueError(f"{names} expired before the step; settle them first")
    F0, F1, s0 = mk0.F[h], mk1.F[h], mk0.sigma[h]
    s1 = np.where(T1 > 0, mk1.sigma[h], s0)
    S0, S1 = mk0.S, mk1.S
    dt_y = (mk1.t_ms - mk0.t_ms) / 1000 / YEAR_S
    g = {k: np.empty(len(q)) for k in ("delta", "gamma", "theta", "vega", "vanna", "volga")}
    for kd in ("C", "P"):
        m = kind == kd
        if m.any():
            gk = black76.greeks_usd(F0[m], K[m], T0[m], s0[m], kd)
            for k in g:
                g[k][m] = gk[k]
    c0 = _unit_usd(F0, K, T0, s0, kind)
    c1 = _unit_usd(F1, K, T1, s1, kind)
    rho0, rho1 = S0 / F0, S1 / F1
    dF, ds = F1 - F0, s1 - s0
    taylor = {"delta": g["delta"] * dF, "gamma": 0.5 * g["gamma"] * dF**2, "theta": g["theta"] * dt_y,
              "vega": g["vega"] * ds, "vanna": g["vanna"] * dF * ds, "volga": 0.5 * g["volga"] * ds**2}
    out = {k: float(np.sum(q * rho0 * v)) for k, v in taylor.items()}
    carry = c0 * (rho1 - rho0)
    out["carry"] = float(np.sum(q * carry))
    out["residual"] = float(np.sum(q * (c1 * rho1 - rho0 * (c0 + sum(taylor.values())) - carry)))
    out["hedge"] = (book.coin_balance + _perp_coin(book)) * (S1 - S0)
    out["total"] = _value(book, S1, q, c1, F1) - _value(book, S0, q, c0, F0)  # = value(mk1) - value(mk0)
    return {k: out[k] for k in (*TERMS, "total")}


class Accountant:
    """Books every event of a configuration into the identity. Each event method first steps the fixed book from
    the last mark to the event's mark, then applies the event at that mark. ``close_day`` returns one ``DAILY_COLS``
    row and starts the next day from its mark. ``no_delivery`` and ``perp_missing`` count the missing-data fallbacks
    (settled at S; hedged at P = S)."""

    def __init__(self, book: Book, mk: Mark):
        self.book = book
        self.mk = mk
        self.v_start = value(book, mk)
        self.no_delivery = 0
        self.perp_missing = 0
        self._reset()

    def _reset(self):
        self.sums = dict.fromkeys(_SUMS, 0.0)
        self.counts = dict.fromkeys(_COUNTS, 0)

    def advance(self, mk1: Mark) -> None:
        """Step the fixed book to ``mk1``. A repeat of the last mark is a zero step and is skipped, so an event
        right after ``advance`` to the same mark (e.g. the 08:00 settlement) does not step from T0 = 0."""
        m0 = self.mk
        if mk1 is m0 or (mk1.t_ms == m0.t_ms and mk1.S == m0.S and np.array_equal(mk1.F, m0.F, equal_nan=True)
                         and np.array_equal(mk1.sigma, m0.sigma, equal_nan=True)):
            return
        a = step_vec(self.book, m0, mk1)
        for k in TERMS:
            self.sums[k] += a[k]
        self.mk = mk1

    def fill(self, f: Fill, mk: Mark, fair_ref_coin: float) -> float:
        """Book fill ``f``; returns ``edge_ref = our_side*qty*(fair - price)*S`` in USD. ``fair_ref_coin`` must be
        the reference value at ``mk`` (the identity needs one valuation), else ValueError."""
        self.advance(mk)
        i = f.inst
        fair = float(_unit_usd(mk.F[i:i + 1], self.book.strike[i:i + 1], mk.T[i:i + 1], mk.sigma[i:i + 1],
                               self.book.kind[i:i + 1])[0] / mk.F[i])
        if not math.isclose(fair_ref_coin, fair, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError(f"fair_ref_coin {fair_ref_coin} is not the reference value {fair} at the mark")
        sq = f.our_side * f.qty
        edge = sq * (fair - f.price) * mk.S
        self.book.add_option(i, sq, -sq * f.price - f.fee_coin, f.t_ms)
        self.sums["edge_ref"] += edge
        self.sums["fee_option"] += f.fee_coin * mk.S
        self.counts["n_fills"] += 1
        self.counts["n_maker" if f.kind == "maker" else "n_crossed"] += 1
        return edge

    def hedge(self, ex: HedgeExec, mk: Mark) -> None:
        """Trade ``ex.dc`` perp contracts at ``ex.P`` (fee and slippage debited in coin, as A's ``trade_perp``);
        ``basis = dc*(S/P - 1)`` and costs ``(fee + slip)*S/P`` at the mark's S."""
        self.advance(mk)
        b = self.book
        pos = ledger.trade_perp(ledger.Position(b.coin_balance, [], b.perp_contracts, b.perp_entry), ex.dc, ex.P,
                                ex.fee_usd + ex.slip_usd)
        b.coin_balance, b.perp_contracts, b.perp_entry = pos.coin_balance, pos.perp_contracts, pos.perp_entry
        r = mk.S / ex.P
        self.sums["basis"] += ex.dc * (r - 1)
        self.sums["fee_hedge"] += ex.fee_usd * r
        self.sums["slip_hedge"] += ex.slip_usd * r
        self.counts["n_hedges"] += 1
        self.perp_missing += bool(ex.perp_missing)

    def settle(self, expiry, D, mk: Mark) -> float:
        """Settle the held instruments expiring at ``expiry`` (ms) in coin, ``max(+-(D - K), 0)/D`` less
        ``delivery_fee_coin``; a missing ``D`` (None or NaN) settles at S and is counted. Returns ``settlement =
        dV + fee*S`` in USD."""
        self.advance(mk)
        if D is None or not math.isfinite(D):
            D = mk.S
            self.no_delivery += 1
        b = self.book
        e = int(expiry.value // 1_000_000) if isinstance(expiry, pd.Timestamp) else int(expiry)
        e_ts = pd.Timestamp(e, unit="ms", tz="UTC")
        v0 = value(b, mk)
        fee_coin = 0.0
        for i in np.flatnonzero((b.expiry == e) & (b.qty != 0)):
            q, K = float(b.qty[i]), float(b.strike[i])
            payoff = max(D - K, 0.0) / D if b.kind[i] == "C" else max(K - D, 0.0) / D
            fee = costs.delivery_fee_coin(abs(q), payoff, e_ts, e_ts)
            b.add_option(i, -q, q * payoff - fee, mk.t_ms)
            fee_coin += fee
        s = value(b, mk) - v0 + fee_coin * mk.S
        self.sums["settlement"] += s
        self.sums["fee_delivery"] += fee_coin * mk.S
        return s

    def close_day(self, mk: Mark, funding_usd: float) -> dict:
        """Step to the day's end mark and return its row: ``pnl = V_end - V_start``, the sums, ``funding``
        (reported, not in pnl), the counts and the end-of-day risk. ``day`` is the UTC date of the instant before
        ``mk`` (a close at 00:00 or at 23:59:59 both belong to the day that ends)."""
        self.advance(mk)
        v_end = value(self.book, mk)
        vega, gamma = risk(self.book.qty, mk)
        row = {"day": pd.Timestamp(mk.t_ms - 1, unit="ms", tz="UTC").normalize(), "pnl": v_end - self.v_start,
               **self.sums, "funding": float(funding_usd), **self.counts,
               "vega_b0": float(vega[0]), "vega_b1": float(vega[1]), "vega_b2": float(vega[2]), "gamma_usd": gamma}
        self.v_start = v_end
        self._reset()
        return {k: row[k] for k in DAILY_COLS}

    def liquidation_adj(self, mk: Mark, h: float) -> float:
        """USD change from valuing longs at sigma - h and shorts at sigma + h (h in vol points) at ``mk``: the cost
        of liquidating the live book across a half-spread of h. Read-only: it does not step, so call it at the mark the
        accountant last stepped to. A long whose sigma - h is <= 0 is valued at a vanishing vol (``SIG_FLOOR``, the
        forward intrinsic), never at a negative sigma; <= 0."""
        b = self.book
        m = (b.qty != 0) & (mk.T > 0)
        if not m.any():
            return 0.0
        q, F, K, T, s, kind = b.qty[m], mk.F[m], b.strike[m], mk.T[m], mk.sigma[m], b.kind[m]
        dv = _unit_usd(F, K, T, np.maximum(s - np.sign(q) * h * VP, SIG_FLOOR), kind) - _unit_usd(F, K, T, s, kind)
        return float(np.sum(q * dv * mk.S / F))
