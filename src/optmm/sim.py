"""The event loop for one configuration-day.

Every taker order of the day meets the phantom quote in force at its time t, rebuilt from data at or before
t_q = t - L (fair IV and quote forward from ``fair.quote_inputs``, inventory known at t - L, greeks of that inventory
at the minute of t - L). Fills, hedges and settlements are booked at the ``ssvi`` reference of the event time
(``RefMarker``) by the ``Accountant``, so the day closes the identity of ``attrib``.

Order of events at one timestamp: step (hour edge) -> funding -> settle (08:00 expiry) -> due hedge -> orders by
(t, oid) -> probes -> minute check. Accounting steps fall at fills, hedges, hour edges, expiries and the day end.

Only these run per order: the skew, two ``price_coin`` calls (``make_quote``), the limits and the depletion. The fair
inputs run once per day (``quote_inputs``), and the greeks of the known inventory once per (minute of t - L,
known-inventory change).
"""

import bisect
import math
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd
from volsurface import black76

from optmm import config, fair, fill, fits, flow, market, quote
from optmm.attrib import DAILY_COLS, Accountant, _unit_usd
from optmm.book import Book, Hedger, Mark, RefMarker, delta_coin, exec_price, risk
from optmm.fill import Depletion

__all__ = ["SimCfg", "DayInputs", "State", "DayResult", "new_state", "run_day", "NOT_QUOTED", "FILL_COLS", "HEDGE_COLS"]

MIN_MS = 60_000
HOUR_MS = 3_600_000
DAY_MS = 86_400_000
NOT_QUOTED = ("no_fair", "stale", "T_lt_2d", "out_of_scope", "not_listed", "limit")
FILL_COLS = ("t_ms", "oid", "inst", "our_side", "qty", "price", "kind", "fee_coin", "tids", "instrument_name",
             "opt_kind", "expiry", "strike", "bucket", "k", "S", "F", "T", "F_q", "sigma_ref", "fair_ref", "fair_own",
             "fair_mark", "edge_ref", "delta_ref", "vega_ref", "taker_total", "fitted", "src_fair", "src_und", "px",
             "fee")
HEDGE_COLS = ("t_ms", "dc", "P", "S", "fee_usd", "slip_usd", "perp_missing")
# event priorities at one timestamp
P_STEP, P_FUND, P_SETTLE, P_HEDGE, P_ORDER, P_PROBE, P_MINUTE = range(7)


@dataclass(frozen=True)
class SimCfg:
    """One configuration. ``h`` and ``kappa`` (vol points) override the ``QuoteCfg``'s; ``band`` is b in
    ``|delta| > b * Q_total``; ``L_s`` the latency; ``q`` the queue share; ``crossed`` "trade" or "withdraw"."""

    fair: str
    h: float
    kappa: float
    band: float
    L_s: float = 1.0
    q: float = 0.5
    crossed: str = "trade"
    combos: bool = False
    currency: str = "BTC"

    def __post_init__(self):
        if self.fair not in ("ssvi", "mark"):
            raise ValueError(f"fair must be 'ssvi' or 'mark', got {self.fair!r}")
        if self.crossed not in fill.CROSSED_MODES:
            raise ValueError(f"crossed must be one of {fill.CROSSED_MODES}, got {self.crossed!r}")

    @property
    def key(self) -> str:
        return (f"{self.currency}_{self.fair}_h{self.h:g}_k{self.kappa:g}_b{self.band:g}_L{self.L_s:g}_q{self.q:g}"
                f"_{'ct' if self.crossed == 'trade' else 'cw'}_c{int(bool(self.combos))}")

    @property
    def L_ms(self) -> int:
        return int(round(self.L_s * 1000))


@dataclass
class DayInputs:
    """One day's data. ``orders`` include combos (dropped unless ``cfg.combos``); ``mb`` is aligned to
    ``orders.names``; ``print_t`` holds non-block print times from day - 2h and ``prior_last`` the last print
    before that (``flow.listed``); ``delivery`` has ``date`` and ``delivery_price``; ``funding`` has ``timestamp``
    and ``interest_1h``."""

    orders: flow.Orders
    dm: market.DayMarket
    mb: fair.MarkBook
    print_t: dict
    prior_last: dict
    delivery: pd.DataFrame
    funding: pd.DataFrame


@dataclass
class State:
    """What a configuration carries from one day to the next. ``acct`` is None until the first day starts;
    ``ratio`` and ``S`` are the reference's held F/S per expiry and spot; ``sigma_last`` the last good reference
    sigma per instrument."""

    book: Book
    hedger: Hedger
    depletion: Depletion
    acct: Accountant | None = None
    ratio: dict = field(default_factory=dict)
    S: float = math.nan
    sigma_last: dict = field(default_factory=dict)


@dataclass
class DayResult:
    """``daily``: one ``DAILY_COLS`` row. ``fills`` (``FILL_COLS``, by time): the ``Fill`` fields with ``inst`` the
    instrument name, the option kind in ``opt_kind``, expiry in ms, the reference at the event (``S``, ``F``,
    ``T``, ``sigma_ref``, ``fair_ref``, ``delta_ref``, ``vega_ref`` USD per vol point), the quote's inputs at t - L
    (``F_q``, ``k``, ``fair_own``, ``fair_mark``, ``src_fair``, ``src_und``, ``fitted``), ``px`` = price and
    ``fee`` = fee_coin (coin). ``hedges``: ``HedgeExec`` rows. ``counts``: integer counts, summable over days (shares
    are ratios of these): ``orders``, ``quoted``, ``not_quoted`` by reason, ``src_fair`` and ``src_und`` over quoted
    orders, fills / crossed / unfitted fills by bucket, ``stale_ref_hours`` (hours with a mark on a held or no fit),
    ``no_fit_hours``, ``stale_und_marks`` / ``stale_und_hours`` (F/S held: stale underlying), ``no_curve_marks``
    (F/S held: the hour has no curve), ``no_spot_marks``, ``held_sigma``, ``no_ref_fill``, and the day's
    ``no_delivery`` and ``perp_missing``. ``probes``: ts, instrument_name, bid, ask (NaN where a side rests 0)."""

    daily: pd.DataFrame
    fills: pd.DataFrame
    hedges: pd.DataFrame
    counts: dict
    probes: pd.DataFrame


def _empty_book() -> Book:
    return Book([], np.zeros(0, np.int64), np.zeros(0), np.zeros(0, dtype="U1"))


def new_state(cfg: SimCfg, qcfg: quote.QuoteCfg) -> State:
    """A flat book, an idle hedger (band ``cfg.band`` times ``qcfg.Q``) and no depletion."""
    return State(_empty_book(), Hedger(cfg.band, qcfg.Q, cfg.currency), Depletion())


# ---------------------------------------------------------------- helpers

def _subset(o: flow.Orders, keep: np.ndarray) -> flow.Orders:
    """The orders where ``keep``, CSR prints included; instrument arrays unchanged."""
    idx = np.flatnonzero(keep)
    starts, ends = o.offsets[idx], o.offsets[idx + 1]
    sizes = ends - starts
    rows = np.concatenate([np.arange(s, e) for s, e in zip(starts, ends, strict=True)]) if len(idx) else \
        np.zeros(0, np.int64)
    return replace(o, t_ms=o.t_ms[idx], oid=o.oid[idx], inst=o.inst[idx], side=o.side[idx], total=o.total[idx],
                   combo=o.combo[idx], offsets=np.r_[0, np.cumsum(sizes)].astype(np.int64), px=o.px[rows],
                   amt=o.amt[rows], tid=o.tid[rows])


def _probe_orders(o: flow.Orders, probe_ms) -> flow.Orders:
    """One pseudo-order per (probe time, instrument), with no prints."""
    p = np.asarray(sorted(probe_ms), dtype=np.int64)
    n = len(o.names)
    t = np.repeat(p, n)
    m = len(t)
    return replace(o, t_ms=t, oid=np.zeros(m, np.int64), inst=np.tile(np.arange(n, dtype=np.int64), len(p)),
                   side=np.zeros(m, np.int64), total=np.zeros(m), combo=np.zeros(m, bool),
                   offsets=np.zeros(m + 1, np.int64), px=np.zeros(0), amt=np.zeros(0), tid=np.zeros(0, dtype=str))


def _rebase(st: State, o: flow.Orders, keep_after_ms: int) -> None:
    """Rebuild the book over the held instruments, the day's instruments and those with a change after
    ``keep_after_ms`` (the only ones ``known_qty`` can still read), carrying quantities, coin, perp and that part of
    the event log. The accountant's last mark is carried onto the new instrument list."""
    old = st.book
    ev_keep = [k for k, t in enumerate(old._ev_t) if t > keep_after_ms]
    carry = {old.names[i] for i in np.flatnonzero(old.qty != 0)} | {old.names[old._ev_i[k]] for k in ev_keep}
    names = [n for n in old.names if n in carry]
    pos_old = {n: i for i, n in enumerate(old.names)}
    meta = {n: (old.expiry[pos_old[n]], old.strike[pos_old[n]], old.kind[pos_old[n]]) for n in names}
    for i, n in enumerate(o.names):
        if n not in meta:
            names.append(n)
            meta[n] = (o.expiry[i], o.strike[i], o.kind[i])
    nb = Book(names, np.array([meta[n][0] for n in names], dtype=np.int64),
              np.array([meta[n][1] for n in names], dtype=float), np.array([meta[n][2] for n in names], dtype="U1"))
    pos = {n: i for i, n in enumerate(names)}
    for n in names:
        if n in pos_old:
            nb.qty[pos[n]] = old.qty[pos_old[n]]
    nb.coin_balance, nb.perp_contracts, nb.perp_entry = old.coin_balance, old.perp_contracts, old.perp_entry
    nb._ev_t = [old._ev_t[k] for k in ev_keep]
    nb._ev_i = [pos[old.names[old._ev_i[k]]] for k in ev_keep]
    nb._ev_before = [old._ev_before[k] for k in ev_keep]
    if st.acct is not None:
        mk = st.acct.mk
        F = np.full(len(names), np.nan)
        sig = np.full(len(names), np.nan)
        for n in names:
            if n in pos_old:
                F[pos[n]], sig[pos[n]] = mk.F[pos_old[n]], mk.sigma[pos_old[n]]
        st.acct.book = nb
        st.acct.mk = nb.make_mark(mk.t_ms, mk.S, F, sig)
    st.book = nb


def _delivery_by_date(df: pd.DataFrame) -> dict:
    if df is None or df.empty:
        return {}
    d = pd.to_datetime(df["date"]).dt.date
    return dict(zip(d, df["delivery_price"].astype(float), strict=True))


# ---------------------------------------------------------------- the day

class _Day:
    def __init__(self, day, inp: DayInputs, cfg: SimCfg, qcfg: quote.QuoteCfg, st: State, terminal: bool, probe_ms):
        self.cfg, self.st, self.inp, self.dm = cfg, st, inp, inp.dm
        self.qc = replace(qcfg, h=cfg.h, kappa=cfg.kappa)
        self.L = cfg.L_ms
        self.D0 = int(fits._utc(day).normalize().value // 1_000_000)
        self.end = self.D0 + (DAY_MS - 1000 if terminal else DAY_MS)  # a terminal day closes at 23:59:59
        self.terminal = terminal
        self.date = pd.Timestamp(self.D0, unit="ms", tz="UTC")
        self.steps = config.tick_steps(cfg.currency)
        o = inp.orders
        t_hi = self.end + 1 if terminal else self.end  # orders at or before a terminal close, before the next day
        keep = (o.t_ms >= self.D0) & (o.t_ms < t_hi)
        if not cfg.combos:
            keep &= ~o.combo
        self.o = _subset(o, keep)
        _rebase(st, self.o, self.D0 - self.L)
        self.book = st.book
        self.o2b = np.array([self.book.index(n, e, k, c) for n, e, k, c in
                             zip(o.names, o.expiry, o.strike, o.kind, strict=True)], dtype=np.int64)
        self.rm = RefMarker(self.dm)
        self.rm.ratio, self.rm.S = st.ratio, st.S
        self.sig_last = np.array([st.sigma_last.get(n, math.nan) for n in self.book.names], dtype=float)
        self.qi, self.listed, self.sig_g = self._inputs(self.o)
        self.s_mark = fair._marks(self.o, inp.mb, self.qi.t_q)
        self.probe_ms = [] if probe_ms is None else [int(p) for p in probe_ms if self.D0 <= int(p) < self.end]
        if self.probe_ms:
            self.po = _probe_orders(o, self.probe_ms)
            self.pqi, self.plisted, self.psig_g = self._inputs(self.po)
        self.delivery = _delivery_by_date(inp.delivery)
        self._rk_key = None
        self._mk = None
        self._mk_need = None
        self.fills, self.hedges, self.probes = [], [], []
        self.funding = 0.0
        self.c = {"orders": len(self.o.t_ms), "quoted": 0, "not_quoted": dict.fromkeys(NOT_QUOTED, 0),
                  "src_fair": {}, "src_und": {}, "fills_by_bucket": {0: 0, 1: 0, 2: 0},
                  "crossed_by_bucket": {0: 0, 1: 0, 2: 0}, "unfitted_by_bucket": {0: 0, 1: 0, 2: 0},
                  "no_ref_fill": 0, "held_sigma": 0}
        self.hours = {"ref": set(), "no_fit": set(), "und": set()}
        self.n_und = self.n_curve = self.n_spot = 0

    def _inputs(self, o):
        listed = flow.listed(o, self.inp.print_t, self.inp.prior_last, self.L)
        qi = fair.quote_inputs(o, self.dm, self.inp.mb, self.cfg.fair, self.L, listed)
        if self.cfg.fair == "ssvi":
            sig_g = qi.sigma
        else:  # greeks always at the H_q SSVI fit, whatever the fair source
            sig_g = fair._ssvi(o, self.dm, qi.t_q, o.expiry[o.inst], o.strike[o.inst], beyond="flat")[0]
        return qi, listed, sig_g

    # ---- reference marks

    def held(self) -> np.ndarray:
        return self.book.qty != 0

    def mark(self, t: int, need: np.ndarray) -> Mark:
        """The ``RefMarker`` mark at t for ``need``; reused within one timestamp while it covers ``need``."""
        if self._mk is not None and self._mk.t_ms == t and not (need & ~self._mk_need).any():
            return self._mk
        rm = self.rm
        before = (rm.stale_F, rm.no_curve, rm.stale_fit, rm.no_fit, rm.no_spot)
        mk = rm.mark(self.book, t, need=need)
        d = [a - b for a, b in zip((rm.stale_F, rm.no_curve, rm.stale_fit, rm.no_fit, rm.no_spot), before,
                                   strict=True)]
        H = t // HOUR_MS * HOUR_MS
        self.n_und += d[0]
        self.n_curve += d[1]
        self.n_spot += d[4]
        if d[0]:
            self.hours["und"].add(H)
        if d[2] or d[3]:
            self.hours["ref"].add(H)
        if d[3]:
            self.hours["no_fit"].add(H)
        live = need & (mk.T > 0)
        bad = live & ~np.isfinite(mk.sigma)
        if bad.any():  # hold the instrument's last good sigma (never let NaN reach risk or delta)
            sig = mk.sigma.copy()
            sig[bad] = self.sig_last[bad]
            self.c["held_sigma"] += int(bad.sum())
            mk = replace(mk, sigma=sig)
        ok = live & np.isfinite(mk.sigma)
        self.sig_last[ok] = mk.sigma[ok]
        self._mk, self._mk_need = mk, need.copy()
        return mk

    # ---- quoting

    def known_risk(self, t: int):
        """``(V_b[3], Gamma$, known qty, S)`` of the inventory known at t - L, greeks at the minute of t - L: quote
        forward and the H_q SSVI fit (the last one with params if H_q has none). None if not finite."""
        book = self.book
        t_q = t - self.L
        tm = t_q // MIN_MS * MIN_MS
        key = (tm, bisect.bisect_right(book._ev_t, t_q))
        if key == self._rk_key:
            return self._rk
        known = book.known_qty(t, self.L)
        held = known != 0
        S = market.spot_at(self.dm, tm)
        F = np.full(len(known), np.nan)
        sig = np.full(len(known), np.nan)
        if held.any():
            ue = np.unique(book.expiry[held])
            Fe = market.forwards(self.dm, np.full(len(ue), tm, dtype=np.int64), ue)[0]
            fit = market.fit_for(self.dm, tm, strict=True) or market.fit_for(self.dm, tm, strict=False)
            for e, f in zip(ue, Fe, strict=True):
                m = held & (book.expiry == e)
                F[m] = f
                if fit is not None:
                    sig[m] = fits.ssvi_iv(fit, int(e), book.strike[m])
        V, G = risk(known, book.make_mark(tm, S, F, sig))
        out = (V, G, known, S) if np.isfinite(V).all() and math.isfinite(G) and math.isfinite(S) else None
        self._rk_key, self._rk = key, out
        return out

    def quote_for(self, qi, listed, sig_g, o, j: int, t: int):
        """``(reason, quote, rest_bid, rest_ask)``: reason is one of ``NOT_QUOTED`` or None when quoted."""
        T = float(qi.T[j])
        if config.T_lt_2d(T):
            return "T_lt_2d", None, 0.0, 0.0
        if qi.bucket[j] < 0:
            return "out_of_scope", None, 0.0, 0.0
        if not listed[j]:
            return "not_listed", None, 0.0, 0.0
        sigma = float(qi.sigma[j])
        if not math.isfinite(sigma):
            return "no_fair", None, 0.0, 0.0
        F = float(qi.F[j])
        if qi.src_und[j] == "stale" or not math.isfinite(F):
            return "stale", None, 0.0, 0.0
        if not abs(float(qi.k[j])) <= fair.K_SCOPE:
            return "out_of_scope", None, 0.0, 0.0
        rk = self.known_risk(t)
        if rk is None:
            return "stale", None, 0.0, 0.0
        V, G, known, S = rk
        i = int(o.inst[j])
        bi = int(self.o2b[i])
        K, kd = float(o.strike[i]), str(o.kind[i])
        b = int(qi.bucket[j])
        sg = float(sig_g[j])
        if not math.isfinite(sg):
            fit = market.fit_for(self.dm, int(qi.t_q[j]), strict=False)
            sg = float(fits.ssvi_iv(fit, int(o.expiry[i]), [K])[0]) if fit is not None else math.nan
        if not math.isfinite(sg):
            return "no_fair", None, 0.0, 0.0
        vega1, gamma1 = quote.unit_greeks(F, K, T, sg, kd, S)
        qt = quote.make_quote(F, K, T, kd, sigma, float(V[b]), self.qc, self.steps)
        Q = self.qc.Q
        pos = float(known[bi])
        bid_lim = math.isfinite(qt.bid) and not quote.side_allowed(1, Q, vega1, gamma1, V[b], G, pos, self.qc, b)
        ask_lim = math.isfinite(qt.ask) and not quote.side_allowed(-1, Q, vega1, gamma1, V[b], G, pos, self.qc, b)
        if bid_lim:
            qt = qt._replace(bid=math.nan, bid_iv=math.nan)
        if ask_lim:
            qt = qt._replace(ask=math.nan, ask_iv=math.nan)
        if not (math.isfinite(qt.bid) or math.isfinite(qt.ask)):
            return "limit", None, 0.0, 0.0
        name = o.names[i]
        dep = self.st.depletion
        rb = min(dep.remaining(name, 1, t, Q), Q) if math.isfinite(qt.bid) else 0.0
        ra = min(dep.remaining(name, -1, t, Q), Q) if math.isfinite(qt.ask) else 0.0
        return None, qt, rb, ra

    # ---- events

    def order(self, j: int) -> None:
        o, qi = self.o, self.qi
        t = int(o.t_ms[j])
        reason, qt, rb, ra = self.quote_for(qi, self.listed, self.sig_g, o, j, t)
        if reason is not None:
            self.c["not_quoted"][reason] += 1
            return
        self.c["quoted"] += 1
        for k, v in (("src_fair", qi.src_fair[j]), ("src_und", qi.src_und[j])):
            self.c[k][str(v)] = self.c[k].get(str(v), 0) + 1
        i = int(o.inst[j])
        bi = int(self.o2b[i])
        s, e = o.offsets[j], o.offsets[j + 1]
        f = fill.match(t, int(o.oid[j]), bi, int(o.side[j]), o.px[s:e], o.amt[s:e], o.tid[s:e], qt, rb, ra,
                       self.cfg.q, self.cfg.crossed, self.date)
        if f is None:
            return
        need = self.held()
        need[bi] = True
        mk = self.mark(t, need)
        if not (math.isfinite(mk.F[bi]) and math.isfinite(mk.sigma[bi]) and mk.T[bi] > 0 and mk.S > 0):
            self.c["no_ref_fill"] += 1  # no reference value at the event: the fill cannot be booked
            return
        self.st.depletion.record(o.names[i], f.our_side, f.qty, t, self.L)
        book = self.book
        fair_ref = float(_unit_usd(mk.F[bi:bi + 1], book.strike[bi:bi + 1], mk.T[bi:bi + 1], mk.sigma[bi:bi + 1],
                                   book.kind[bi:bi + 1])[0] / mk.F[bi])
        edge = self.st.acct.fill(f, mk, fair_ref)
        self.fill_row(f, j, i, bi, mk, fair_ref, edge)
        self.st.hedger.check(t, delta_coin(book, mk))

    def fill_row(self, f, j, i, bi, mk, fair_ref, edge) -> None:
        o, qi = self.o, self.qi
        K, kd = float(o.strike[i]), str(o.kind[i])
        Fq, T = float(qi.F[j]), float(qi.T[j])
        g = black76.greeks_usd(mk.F[bi], K, mk.T[bi], mk.sigma[bi], kd)
        sm = float(self.s_mark[j])
        b = int(qi.bucket[j])
        self.c["fills_by_bucket"][b] += 1
        self.c["crossed_by_bucket"][b] += f.kind == "crossed"
        self.c["unfitted_by_bucket"][b] += not bool(qi.fitted[j])
        self.fills.append({
            "t_ms": f.t_ms, "oid": f.oid, "inst": o.names[i], "our_side": f.our_side, "qty": f.qty, "price": f.price,
            "kind": f.kind, "fee_coin": f.fee_coin, "tids": f.tids, "instrument_name": o.names[i], "opt_kind": kd,
            "expiry": int(o.expiry[i]), "strike": K, "bucket": b, "k": float(qi.k[j]), "S": mk.S,
            "F": float(mk.F[bi]), "T": float(mk.T[bi]), "F_q": Fq, "sigma_ref": float(mk.sigma[bi]),
            "fair_ref": fair_ref, "fair_own": float(black76.price_coin(Fq, K, T, float(qi.sigma[j]), kd)),
            "fair_mark": float(black76.price_coin(Fq, K, T, sm, kd)) if math.isfinite(sm) else math.nan,
            "edge_ref": edge, "delta_ref": float(g["delta"]), "vega_ref": float(g["vega"]) * quote.VP,
            "taker_total": float(o.total[j]), "fitted": bool(qi.fitted[j]), "src_fair": str(qi.src_fair[j]),
            "src_und": str(qi.src_und[j]), "px": f.price, "fee": f.fee_coin,
        })

    def probe(self, r: int) -> None:
        po = self.po
        t = int(po.t_ms[r])
        reason, qt, rb, ra = self.quote_for(self.pqi, self.plisted, self.psig_g, po, r, t)
        if reason is not None:
            return
        self.probes.append({"ts": t, "instrument_name": po.names[int(po.inst[r])],
                            "bid": qt.bid if rb > 0 else math.nan, "ask": qt.ask if ra > 0 else math.nan})

    def step(self, t: int) -> None:
        self.st.acct.advance(self.mark(t, self.held()))

    def settle(self, t: int) -> None:
        mk = self.mark(t, self.held())
        acct = self.st.acct
        acct.advance(mk)
        book = self.book
        for e in np.unique(book.expiry[(book.qty != 0) & (book.expiry <= t)]):  # held and expired only
            d = pd.Timestamp(int(e), unit="ms", tz="UTC").date()
            acct.settle(int(e), self.delivery.get(d), mk)

    def hedge(self, t: int) -> None:
        h = self.st.hedger
        if h.due_ms is None or h.due_ms > t:
            return
        mk = self.mark(t, self.held())
        ex = h.execute(delta_coin(self.book, mk), mk.S, exec_price(self.dm, h.due_ms), self.date)
        if ex is not None:
            self.st.acct.hedge(ex, mk)
            self.hedges.append(dict(ex.__dict__))

    def minute(self, t: int) -> None:
        held = self.held()
        mk = self.mark(t, held) if held.any() else self.st.acct.mk  # no option held: delta is coin and perp only
        self.st.hedger.check(t, delta_coin(self.book, mk))

    def events(self):
        D0, end = self.D0, self.end
        ts, pr, ix = [], [], []

        def add(t, p, i):
            ts.append(int(t))
            pr.append(p)
            ix.append(int(i))

        for k in range(24):
            if D0 + k * HOUR_MS < end:
                add(D0 + k * HOUR_MS, P_STEP, k)
        fu = self.inp.funding
        if fu is not None and not fu.empty:
            for k, (t, r) in enumerate(zip(fu["timestamp"].to_numpy(np.int64), fu["interest_1h"].to_numpy(float),
                                           strict=True)):
                if D0 <= t < end and math.isfinite(r):
                    add(t, P_FUND, k)
        exp = {int(e) for e in self.book.expiry if D0 <= e < end} | {D0 + 8 * HOUR_MS}
        for e in sorted(exp):
            add(e, P_SETTLE, 0)
        for m in range(1440):
            if D0 + m * MIN_MS < end:
                add(D0 + m * MIN_MS, P_HEDGE, m)
                add(D0 + m * MIN_MS, P_MINUTE, m)
        for j, t in enumerate(self.o.t_ms):
            add(t, P_ORDER, j)
        if self.probe_ms:
            for r, t in enumerate(self.po.t_ms):
                add(t, P_PROBE, r)
        ts, pr, ix = np.array(ts, np.int64), np.array(pr, np.int64), np.array(ix, np.int64)
        o = np.lexsort((ix, pr, ts))
        return ts[o], pr[o], ix[o]

    def run(self) -> DayResult:
        st = self.st
        if st.acct is None:  # a configuration's first day starts here, flat or from a seeded book
            st.acct = Accountant(self.book, self.mark(self.D0, self.held()))
        acct = st.acct
        nd0, pm0 = acct.no_delivery, acct.perp_missing
        fu = self.inp.funding
        for t, p, i in zip(*self.events(), strict=True):
            t, i = int(t), int(i)
            if p == P_ORDER:
                self.order(i)
            elif p == P_MINUTE:
                self.minute(t)
            elif p == P_HEDGE:
                self.hedge(t)
            elif p == P_STEP:
                self.step(t)
            elif p == P_SETTLE:
                self.settle(t)
            elif p == P_PROBE:
                self.probe(i)
            elif p == P_FUND:  # reported, not netted: a long perp pays a positive rate
                self.funding -= self.book.perp_contracts * float(fu["interest_1h"].iloc[i])
        row = acct.close_day(self.mark(self.end, self.held()), self.funding)
        st.ratio, st.S = self.rm.ratio, self.rm.S
        st.sigma_last = {n: s for n, s in zip(self.book.names, self.sig_last, strict=True) if math.isfinite(s)}
        c = self.c
        c.update({"stale_ref_hours": len(self.hours["ref"]), "no_fit_hours": len(self.hours["no_fit"]),
                  "stale_und_marks": self.n_und, "stale_und_hours": len(self.hours["und"]),
                  "no_curve_marks": self.n_curve, "no_spot_marks": self.n_spot,
                  "no_delivery": acct.no_delivery - nd0, "perp_missing": acct.perp_missing - pm0})
        fills = pd.DataFrame(self.fills, columns=list(FILL_COLS))
        hedges = pd.DataFrame(self.hedges, columns=list(HEDGE_COLS))
        probes = pd.DataFrame(self.probes, columns=["ts", "instrument_name", "bid", "ask"])
        return DayResult(pd.DataFrame([row], columns=list(DAILY_COLS)), fills, hedges, c, probes)


def run_day(day, inp: DayInputs, cfg: SimCfg, qcfg: quote.QuoteCfg, state: State, terminal: bool = False,
            probe_ms=None) -> tuple[State, DayResult]:
    """Run one configuration over one day from ``state`` and return the updated state and the day's results.

    A non-terminal day runs [00:00, 24:00) and closes at the next 00:00 (that hour's fit); a terminal day (a split's
    last) runs to 23:59:59 and closes there with the 23:00 fit, reading nothing later. ``probe_ms``: times at which
    the quote in force on every instrument of the day is recorded (``probes``)."""
    return state, _Day(day, inp, cfg, qcfg, state, terminal, probe_ms).run()
