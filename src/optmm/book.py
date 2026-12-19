"""Option book, Greek risk and the delta hedger.

Option kind is "C"/"P" and expiry is in ms, as A's ``black76`` and ``Orders`` use them. Coin units throughout; USD
perp contracts are USD face. ``RefMarker`` builds the ssvi reference ``Mark`` used for hedge delta and valuation by
both fair sources.
"""

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from volsurface import black76, costs, instruments, ledger

from optmm import fits, market
from optmm.config import YEAR_DAYS, bucket

__all__ = ["Mark", "Book", "delta_coin", "risk", "Hedger", "HedgeExec", "RefMarker", "exec_price"]

YEAR_MS = YEAR_DAYS * 86_400_000
VP = 0.01
CANDLE_MS = 60_000


@dataclass(frozen=True)
class Mark:
    """Per-instrument state at ``t_ms``, arrays aligned to the book's instruments: ``F`` forward, ``sigma`` IV,
    ``T`` year fraction (0 once expired). ``S`` is spot. ``K`` and ``kind`` repeat the book's strikes and kinds
    (set by ``Book.make_mark``) so that ``risk(qty, mk)`` needs no book."""

    t_ms: int
    S: float
    F: np.ndarray
    sigma: np.ndarray
    T: np.ndarray
    K: np.ndarray | None = None
    kind: np.ndarray | None = None


class Book:
    """Option quantities (coin, negative = short) over a fixed instrument list, a coin balance and one perp leg.

    ``add_option`` records each change with its time so ``known_qty(t, L)`` can return the book as the quoter saw
    it at ``t - L`` (fills must be added in time order).
    """

    def __init__(self, names, expiry, strike, kind):
        self.names = list(names)
        self.expiry = np.asarray(expiry, dtype=np.int64)
        self.strike = np.asarray(strike, dtype=float)
        self.kind = np.asarray(kind)
        if not np.isin(self.kind, ["C", "P"]).all():
            raise ValueError(f"kind must be 'C' or 'P', got {self.kind!r}")
        self.qty = np.zeros(len(self.names))
        self.coin_balance = 0.0
        self.perp_contracts = 0.0
        self.perp_entry = math.nan
        self._ins = [instruments.parse(n) for n in self.names]
        self._pos = {(int(e), float(k), str(c)): i
                     for i, (e, k, c) in enumerate(zip(self.expiry, self.strike, self.kind, strict=True))}
        self._ev_t: list[int] = []
        self._ev_i: list[int] = []
        self._ev_before: list[float] = []

    def index(self, name, expiry, strike, kind) -> int:
        """Position of an instrument (``expiry`` in ms or a Timestamp); KeyError if the book does not list it."""
        e = int(expiry.value // 1_000_000) if isinstance(expiry, pd.Timestamp) else int(expiry)
        try:
            return self._pos[(e, float(strike), str(kind))]
        except KeyError:
            raise KeyError(f"{name} not in the book's instruments") from None

    def add_option(self, i, qty, coin_delta, t_ms):
        """Add signed ``qty`` of instrument ``i`` and ``coin_delta`` to the coin balance at ``t_ms``."""
        t_ms = int(t_ms)
        if self._ev_t and t_ms < self._ev_t[-1]:
            raise ValueError("add_option calls must be in time order")
        self._ev_t.append(t_ms)
        self._ev_i.append(int(i))
        self._ev_before.append(float(self.qty[i]))
        self.qty[i] += qty
        self.coin_balance += coin_delta

    def known_qty(self, t_ms, L_ms) -> np.ndarray:
        """Quantities after the changes made at or before ``t_ms - L_ms``."""
        cut = int(t_ms) - int(L_ms)
        known = self.qty.copy()
        k = len(self._ev_t) - 1
        while k >= 0 and self._ev_t[k] > cut:
            known[self._ev_i[k]] = self._ev_before[k]  # the earliest change in the window wins
            k -= 1
        return known

    def position(self) -> ledger.Position:
        return ledger.Position(self.coin_balance, [(self._ins[i], float(q)) for i, q in enumerate(self.qty) if q != 0],
                               self.perp_contracts, self.perp_entry)

    def make_mark(self, t_ms, S, F, sigma) -> Mark:
        """A ``Mark`` at ``t_ms`` with T from the expiries (floored at 0) and the book's strikes and kinds."""
        T = np.maximum((self.expiry - int(t_ms)) / YEAR_MS, 0.0)
        return Mark(int(t_ms), float(S), np.asarray(F, dtype=float), np.asarray(sigma, dtype=float), T,
                    self.strike, self.kind)


def delta_coin(book: Book, mk: Mark) -> float:
    """``ledger.hedge_delta`` of the book at ``mk``: coin balance + perp coin exposure + sum qty * Black-76 delta
    (the intrinsic step at T <= 0). Flat instruments are skipped, whatever their mark."""
    perp = ledger.Position(book.coin_balance, [], book.perp_contracts, book.perp_entry)  # the options do not enter
    d = book.coin_balance + float(ledger.perp_coin_exposure(perp))
    live = book.qty != 0
    for kd in ("C", "P"):
        m = live & (book.kind == kd)
        if not m.any():
            continue
        T = mk.T[m]
        F, K = mk.F[m], book.strike[m]
        dl = np.where(T > 0, black76.greeks_usd(F, K, np.where(T > 0, T, 1.0), mk.sigma[m], kd)["delta"],
                      (F > K).astype(float) if kd == "C" else -(F < K).astype(float))
        d += float(np.sum(book.qty[m] * dl))
    return d


def risk(qty, mk: Mark) -> tuple[np.ndarray, float]:
    """``(vega per bucket, Gamma$)`` of ``qty`` at ``mk``; vega in USD per vol point, Gamma$ = gamma * F * S * 0.01
    (as ``quote.unit_greeks``). Buckets are (0, 7], (7, 30], (30, 120] d by the instrument's own T: a held position
    below 2 d keeps its vega in bucket 0. Expired and flat instruments count for nothing."""
    qty = np.asarray(qty, dtype=float)
    vega = np.zeros(3)
    m = (qty != 0) & (mk.T > 0)
    if not m.any():
        return vega, 0.0
    if mk.K is None:
        raise ValueError("risk needs a Mark with K (build it with Book.make_mark)")
    T = mk.T[m]
    g = black76.greeks_usd(mk.F[m], mk.K[m], T, mk.sigma[m], "C")  # vega and gamma do not depend on the kind
    v = qty[m] * g["vega"] * VP
    b = np.array([bucket(float(t)) for t in T])
    ok = b >= 0
    np.add.at(vega, b[ok], v[ok])
    return vega, float(np.sum(qty[m] * g["gamma"] * mk.F[m] * mk.S * 0.01))


@dataclass
class HedgeExec:
    """One executed hedge: ``dc`` USD contracts at perp price ``P`` while spot is ``S``. ``perp_missing`` marks a
    hedge priced at P = S because no perp candle had closed."""

    t_ms: int
    dc: float
    P: float
    S: float
    fee_usd: float
    slip_usd: float
    perp_missing: bool


class Hedger:
    """Hedges ``|delta| > band * Q_total`` in the perp at the first 1-minute candle close strictly after the
    decision, sized with the delta at execution."""

    def __init__(self, band: float, Q_total: float, currency: str):
        self.band = band
        self.Q_total = Q_total
        self.currency = currency.upper()
        self.contract_usd = costs.perp_contract_usd(self.currency)
        self.due_ms: int | None = None

    def check(self, t_ms, delta) -> None:
        """Schedule a hedge at the next candle close if ``|delta|`` is outside the band; a pending one stays."""
        if self.due_ms is None and abs(delta) > self.band * self.Q_total:
            self.due_ms = (int(t_ms) // CANDLE_MS + 1) * CANDLE_MS

    def size(self, delta, S) -> float:
        """USD contracts that neutralise ``delta`` at ``S``, rounded to whole contracts (half away from zero)."""
        x = float(ledger.contracts_to_neutralize(delta, S)) / self.contract_usd
        return math.copysign(math.floor(abs(x) + 0.5), x) * self.contract_usd

    def cost(self, dc, P, t) -> tuple[float, float]:
        """``(taker fee, one-tick slippage)`` in USD, as A: ``t`` is the date for the fee regime."""
        return (costs.perp_fee_usd(dc, t),
                costs.hedge_slippage_usd(dc / self.contract_usd, self.currency, P, 1))

    def execute(self, delta, S, P, date) -> HedgeExec | None:
        """Execute the pending hedge at ``due_ms``: ``delta`` and ``S`` are the values at execution, ``P`` the
        candle close (NaN = no candle: P = S, flagged). Clears ``due_ms``; None if it rounds to no contracts."""
        t, self.due_ms = self.due_ms, None
        missing = not math.isfinite(P)
        P = float(S) if missing else float(P)
        dc = self.size(delta, S)
        if dc == 0:
            return None
        fee, slip = self.cost(dc, P, date)
        return HedgeExec(t, dc, P, float(S), fee, slip, missing)


def exec_price(dm: market.DayMarket, t_ms) -> float:
    """Close of the candle starting at ``t_ms - 60 s`` (the one closing at ``t_ms``); NaN if that exact candle is
    absent or not finite. ``Hedger.execute`` turns NaN into P = S and flags it."""
    if dm.perp is None or dm.perp.empty:
        return math.nan
    p = dm.perp.get(int(t_ms) - CANDLE_MS, math.nan)
    return float(p) if math.isfinite(p) else math.nan


class RefMarker:
    """Builds the ssvi reference ``Mark`` of a book (hedge delta, valuation, attribution; both fair sources).

    Sigma is the hour's SSVI fit, sticky strike (``fits.ssvi_iv``); a missing fit holds the last one with params.
    F is ``market.forwards``; where it is NaN F holds the last finite F/S per expiry times S. Counters, by cause:
    ``stale_F`` marks with a held ratio because the underlying is stale (the hour's curve gives F_H), ``no_curve``
    marks with a held ratio because the hour has no curve (no fit inputs), ``stale_fit`` marks on a held fit,
    ``no_fit`` marks with no fit at all, ``no_spot`` marks with no S (S held).

    ``mark(..., need=mask)`` computes F and sigma only for the instruments in ``mask`` (NaN elsewhere): the event
    loop passes the held instruments (plus the one being filled), which is all ``value``, ``step_vec``, ``risk``
    and ``delta_coin`` read.
    """

    def __init__(self, dm: market.DayMarket):
        self.dm = dm
        self.ratio: dict[int, float] = {}
        self.S = math.nan
        self.stale_F = self.no_curve = self.stale_fit = self.no_fit = self.no_spot = 0

    def mark(self, book: Book, t_ms, need=None) -> Mark:
        t = int(t_ms)
        dm = self.dm
        S = market.spot_at(dm, t)
        if not math.isfinite(S):
            self.no_spot += 1
            S = self.S
        self.S = S
        fit = market.fit_for(dm, t, strict=False)
        if fit is None:
            self.no_fit += 1
        elif fit.at != market.floor_hour(t):
            self.stale_fit += 1
        n = len(book.names)
        sigma = np.full(n, np.nan)
        F = np.full(n, np.nan)
        live = book.expiry > t
        sel = np.ones(n, bool) if need is None else np.asarray(need, dtype=bool)
        ue = np.unique(book.expiry[sel])
        f_all = market.forwards(dm, np.full(len(ue), t, dtype=np.int64), ue)[0] if len(ue) else np.zeros(0)
        fit_H = dm.fits.get(market.floor_hour(t))
        held_und = held_curve = False
        for e, f in zip(ue, f_all, strict=True):
            m = (book.expiry == e) & sel
            e = int(e)
            f = float(f)
            if fit is not None:
                sigma[m] = fits.ssvi_iv(fit, e, book.strike[m])
            if math.isfinite(f) and S > 0:
                self.ratio[e] = f / S
            elif e not in self.ratio and fit is not None:
                f0 = fits.curve(fit)(e)[0]
                if math.isfinite(f0) and fit.basis_index > 0:
                    self.ratio[e] = f0 / fit.basis_index
            if not math.isfinite(f):
                f = self.ratio.get(e, math.nan) * S
                if (m & live).any():  # by cause: the underlying is stale only if the hour's curve gives F_H
                    if fit_H is not None and math.isfinite(fits.curve(fit_H)(e)[0]):
                        held_und = True
                    else:
                        held_curve = True
            F[m] = f
        self.stale_F += held_und
        self.no_curve += held_curve
        sigma[~live] = 0.0
        return book.make_mark(t, S, F, sigma)
