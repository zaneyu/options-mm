"""Synthetic data for optmm tests. Nothing here reads real data.

Public API (later tasks build on it; keep these signatures stable):

- ``PLANTED``: the SSVI surface every synthetic price comes from. ``theta = 0.36 T`` (ATM vol 0.6), rho -0.3.
- ``planted_iv(F, K, T)``: PLANTED's IV at strike K, forward F, year fraction T (scalars or arrays).
- ``write_store(root, currency, start, end, seed=0) -> dict``: an A-layout store (paths by A's
  ``periods.split_of``) with option prints, perp / USDC / dated-future 1-minute candles, delivery and funding.
- ``delete_trades(root, currency, ids)``: rewrites the store's option-trade files without the given ``trade_id``s.
- ``planted_dm(idx_age_ms, perp_age_ms) -> (dm, t_q_ms, ref)``: a one-hour ``DayMarket`` for ``market.fwd_at``.
- ``mark_case(age_min, mark_coin=None, itm_call=False) -> (orders, dm, mb)``: one order with one earlier mark.
- ``planted_sigma(orders, i)``: PLANTED's IV for order ``i`` at the mark_case print time and forward.
- ``with_wild_data(dm, mb, orders, L_ms) -> (dm, mb)``: copies with wild data in (t - L, t] of every order.
- ``fills_df(**cols)``: a fills frame with defaults for the columns not given.
- ``random_books(n, seed, dts)``, ``ledger_value_args(book, mk)``: random option books for Tasks 6-7 (use
  ``optmm.book``).
- ``planted_day(**variant) -> PlantedDay`` (``.day``, ``.inp``, ``.dm``, ``.seed_book()``): the event loop's planted
  day (Task 9).
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from volsurface import black76, instruments, periods
from volsurface.ssvi import SSVIParams

from optmm import fair, flow, market
from optmm.fits import HourFit

PLANTED = SSVIParams({0.01: 0.0036, 1.0: 0.36}, -0.3, 0.4, 0.5)

YEAR_MS = 365 * 86_400_000
MIN_MS = 60_000
HOUR_MS = 3_600_000
DAY_MS = 86_400_000
BASIS = 0.05  # annualised log-basis of every forward over the perp
SPOT0 = {"BTC": 100_000.0, "ETH": 3_000.0}
STRIKE_STEP = {"BTC": 1_000.0, "ETH": 50.0}
TRADE_COLS = ["amount", "contracts", "direction", "index_price", "instrument_name", "iv", "mark_price", "price",
              "tick_direction", "timestamp", "trade_id", "trade_seq", "block_trade_id", "combo_id"]


def ts(s) -> pd.Timestamp:
    t = pd.Timestamp(s)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def to_ms(t) -> int:
    return int(ts(t).value // 1_000_000)


def opt_name(currency: str, expiry, K: float, kind: str) -> str:
    e = ts(expiry)
    return f"{currency}-{e.day}{e.strftime('%b').upper()}{e.strftime('%y')}-{int(K)}-{kind}"


def fut_name(currency: str, expiry) -> str:
    e = ts(expiry)
    return f"{currency}-{e.day}{e.strftime('%b').upper()}{e.strftime('%y')}"


def planted_iv(F, K, T):
    """sqrt(w(k, T) / T) of PLANTED, k = ln(K/F); elementwise over broadcast arrays (T > 0)."""
    F, K, T = np.broadcast_arrays(*(np.asarray(x, dtype=float) for x in (F, K, T)))
    k = np.log(K / F)
    out = np.array([np.sqrt(PLANTED.w(kk, tt) / tt) for kk, tt in zip(k.ravel(), T.ravel(), strict=True)])
    return out.reshape(F.shape) if F.ndim else float(out[0])


def _price_coin(F, K, T, sigma, kind):
    out = np.empty(len(F))
    for kd in ("C", "P"):
        m = kind == kd
        if m.any():
            out[m] = black76.price_coin(F[m], K[m], T[m], sigma[m], kd)
    return out


# ---------------------------------------------------------------- store

def _path(root: Path, day: pd.Timestamp, subdir: str) -> Path:
    p = Path(root) / periods.split_of(day) / subdir / f"{day.date()}.parquet"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _candles(starts: np.ndarray, close: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({"timestamp": starts.astype(np.int64), "open": close, "high": close, "low": close,
                         "close": close, "volume": 1.0, "cost": close})


def _expiries(start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
    """Fridays 08:00 from ``start`` to ``end`` + 60 days."""
    days = pd.date_range(start.normalize(), end.normalize() + pd.Timedelta(days=60), freq="D")
    return [d + pd.Timedelta(hours=8) for d in days if d.day_of_week == 4]


def write_store(root, currency: str, start, end, seed: int = 0) -> dict:
    """Write every UTC day of [start, end] (dates) as A's downloader lays it out, all priced off ``PLANTED``.

    - Spot S is a per-minute lognormal walk at 60% vol from ``SPOT0``; the candle starting at minute m closes at
      S[m]. The perp and ``{CUR}_USDC`` (x 0.9998) follow S; each Friday expiry's forward is S exp(BASIS T), and
      expiries that are the last Friday of their month also get a dated-future candle series.
    - Option prints, every hour and every live expiry (0.5 d < T <= 60 d), at the 7 strikes nearest the forward:
      one call and one put with the same taker direction, 1-30 s apart (parity pairs). The mark is Black-76 at
      PLANTED's IV at the print's forward and T; the price is the mark +- (1% + 1 tick) for a taker buy / sell,
      rounded to 0.0001; ``iv`` is PLANTED's IV in percent; ``index_price`` is S of the print's minute.
    - About 2% of prints carry a ``block_trade_id`` and 3% a ``combo_id``. ``trade_id`` is a string ("ETH-..." for
      ETH), increasing in time; ``trade_seq`` counts per instrument.
    - Delivery: one row per day, the 08:00 spot. Funding: one row per hour.

    Returns ``{"trades": n_rows, "expiries": [...], "futures": [names], "spot": Series of S by minute start (ms)}``.
    """
    cur = currency.upper()
    rng = np.random.default_rng(seed)
    days = pd.date_range(ts(start).normalize(), ts(end).normalize(), freq="D")
    t0 = to_ms(days[0])
    n_min = len(days) * 1440
    step = 0.6 / np.sqrt(365 * 1440)
    spot = SPOT0[cur] * np.exp(np.cumsum(rng.normal(0.0, step, n_min)) - step * rng.normal())
    starts = t0 + MIN_MS * np.arange(n_min, dtype=np.int64)
    expiries = _expiries(days[0], days[-1])
    exp_ms = np.array([to_ms(e) for e in expiries], dtype=np.int64)
    futs = [e for e in expiries if (e + pd.Timedelta(days=7)).month != e.month]
    kstep = STRIKE_STEP[cur]
    tid = 300_000_000
    seq: dict[str, int] = {}
    n_rows = 0
    for di, day in enumerate(days):
        rows = []
        for h in range(24):
            hour_ms = to_ms(day) + h * HOUR_MS
            for e, ems in zip(expiries, exp_ms, strict=True):
                T_h = (ems - hour_ms) / YEAR_MS
                if not (0.5 / 365 < T_h <= 60 / 365):
                    continue
                m0 = (hour_ms - t0) // MIN_MS
                F_h = spot[m0] * np.exp(BASIS * T_h)
                grid = np.round(F_h / kstep) * kstep + kstep * np.arange(-3, 4)
                for K in grid:
                    t1 = hour_ms + int(rng.integers(1_000, HOUR_MS - 31_000))
                    side = "buy" if rng.random() < 0.5 else "sell"
                    for kind, t in (("C", t1), ("P", t1 + int(rng.integers(1_000, 30_000)))):
                        rows.append((t, opt_name(cur, e, K, kind), side, ems, K, kind))
        rows.sort(key=lambda r: r[0])
        t = np.array([r[0] for r in rows], dtype=np.int64)
        ems = np.array([r[3] for r in rows], dtype=np.int64)
        K = np.array([r[4] for r in rows], dtype=float)
        kind = np.array([r[5] for r in rows])
        sgn = np.array([1.0 if r[2] == "buy" else -1.0 for r in rows])
        S_t = spot[(t - t0) // MIN_MS]
        T = (ems - t) / YEAR_MS
        F = S_t * np.exp(BASIS * T)
        sig = planted_iv(F, K, T)
        mark = _price_coin(F, K, T, sig, kind)
        price = np.maximum(np.round((mark * (1 + 0.01 * sgn) + sgn * 1e-4) / 1e-4) * 1e-4, 1e-4)
        u = rng.random(len(rows))
        names = [r[1] for r in rows]
        ids, seqs = [], []
        for nm in names:
            tid += 1
            ids.append(f"ETH-{tid}" if cur == "ETH" else str(tid))
            seq[nm] = seq.get(nm, 0) + 1
            seqs.append(seq[nm])
        amt = rng.choice([0.1, 0.5, 1.0, 2.0, 5.0], len(rows))
        df = pd.DataFrame({
            "amount": amt, "contracts": amt, "direction": [r[2] for r in rows], "index_price": S_t,
            "instrument_name": names, "iv": 100 * sig, "mark_price": mark, "price": price, "tick_direction": 0,
            "timestamp": t, "trade_id": ids, "trade_seq": np.array(seqs, dtype=np.int64),
            "block_trade_id": [f"BLOCK-{i}" if x < 0.02 else None for i, x in zip(ids, u, strict=True)],
            "combo_id": [f"{cur}-COMBO-{i}" if 0.02 <= x < 0.05 else None for i, x in zip(ids, u, strict=True)],
        })[TRADE_COLS]
        for c in ("block_trade_id", "combo_id"):
            df[c] = df[c].astype("string")
        df["expiry"] = pd.to_datetime(ems, unit="ms", utc=True).astype("datetime64[ns, UTC]")
        df["strike"] = K
        df["opt_kind"] = pd.array(kind, dtype="string")
        df.to_parquet(_path(root, day, f"trades/{cur}/option"), index=False)
        n_rows += len(df)
        sl = slice(di * 1440, (di + 1) * 1440)
        _candles(starts[sl], spot[sl]).to_parquet(_path(root, day, f"candles/{cur}-PERPETUAL"), index=False)
        _candles(starts[sl], spot[sl] * 0.9998).to_parquet(_path(root, day, f"candles/{cur}_USDC"), index=False)
        for e in futs:
            if e <= day:
                continue
            Tf = (to_ms(e) - (starts[sl] + MIN_MS)) / YEAR_MS
            _candles(starts[sl], spot[sl] * np.exp(BASIS * Tf)).to_parquet(
                _path(root, day, f"candles/{fut_name(cur, e)}"), index=False)
        pd.DataFrame({"date": [str(day.date())], "delivery_price": [float(spot[di * 1440 + 479])],
                      "currency": [cur]}).to_parquet(_path(root, day, f"delivery/{cur}"), index=False)
        hrs = to_ms(day) + HOUR_MS * np.arange(24, dtype=np.int64)
        idx = spot[(hrs - t0) // MIN_MS]
        pd.DataFrame({"timestamp": hrs, "index_price": idx, "prev_index_price": idx, "interest_8h": 1e-4,
                      "interest_1h": 1.25e-5}).to_parquet(_path(root, day, f"funding/{cur}"), index=False)
    return {"trades": n_rows, "expiries": expiries, "futures": [fut_name(cur, e) for e in futs],
            "spot": pd.Series(spot, index=starts)}


def delete_trades(root, currency: str, ids) -> int:
    """Rewrite every option-trade file of ``currency`` under ``root`` without the rows whose ``trade_id`` is in
    ``ids``; returns the number of rows deleted."""
    ids = {str(i) for i in ids}
    n = 0
    for f in sorted(Path(root).glob(f"*/trades/{currency.upper()}/option/*.parquet")):
        df = pd.read_parquet(f)
        drop = df["trade_id"].astype(str).isin(ids)
        if drop.any():
            df[~drop].reset_index(drop=True).to_parquet(f, index=False)
            n += int(drop.sum())
    return n


# ---------------------------------------------------------------- hand-built markets

DAY0 = ts("2025-03-03")
E0 = ts("2025-03-28 08:00")
P0 = to_ms("2025-03-03 10:10")  # mark_case: time of the earlier print


def flat_fit(H, F=SPOT0["BTC"], E=E0, basis=SPOT0["BTC"]) -> HourFit:
    """An ``HourFit`` at H with PLANTED, E fitted, F_H(E) = F (as a dated future) and the perp at ``basis``."""
    H = ts(H)
    return HourFit(at=H, params=PLANTED, T={E: (E - H).total_seconds() / (YEAR_MS / 1000)},
                   curve_inputs=({E: float(F)}, float(basis), {}), basis_index=float(basis))


def _flat_dm(S=SPOT0["BTC"], F=SPOT0["BTC"], day=DAY0, E=E0) -> market.DayMarket:
    """A day with the index at S every 10 s, perp and USDC candles at S every minute (from day - 2 h), and a
    ``flat_fit`` every hour from day - 1 h to day + 24 h."""
    lo, hi = to_ms(day) - 2 * HOUR_MS, to_ms(day) + DAY_MS
    idx_t = np.arange(lo, hi, 10_000, dtype=np.int64)
    c = pd.Series(S, index=np.arange(lo, hi, MIN_MS, dtype=np.int64), dtype=float)
    fits = {day + pd.Timedelta(hours=h): flat_fit(day + pd.Timedelta(hours=h), F, E, S) for h in range(-1, 25)}
    return market.DayMarket("BTC", day, idx_t, np.full(len(idx_t), float(S)), c, c.copy(), fits)


class Ref:
    """Expected values for ``planted_dm``."""

    def __init__(self, **kw):
        self.__dict__.update(kw)


def planted_dm(idx_age_ms: int, perp_age_ms: int):
    """``(dm, t_q_ms, ref)`` for ``market.fwd_at`` at t_q = 2025-03-03 10:30:30.

    The 10:00 fit has F_H(E) = ``ref.F_H`` and ``basis_index`` = ``ref.basis``. Index prints: one at 09:55 (the
    basis), some between 10:00 and the last one, which is ``ref.idx`` at t_q - ``idx_age_ms``, and a wild one after
    t_q. Perp candles every 60 s from 08:00; the last fully closed by t_q closes at t_q - ``perp_age_ms`` with
    ``ref.perp_t``; ``ref.perp_H`` is the close of the last candle closed by 10:00. ``ref.E`` is the expiry.
    """
    H = ts("2025-03-03 10:00")
    Hm = to_ms(H)
    t_q = Hm + 30 * MIN_MS + 30_000
    F_H, basis, idx = 101_000.0, 100_050.0, 100_500.0
    t_last = t_q - idx_age_ms
    mid = [t for t in range(Hm + 60_000, t_last, 60_000)]
    idx_t = np.array([Hm - 5 * MIN_MS, *mid, t_last, t_q + 10_000], dtype=np.int64)
    idx_px = np.array([basis, *[100_200.0 + j for j in range(len(mid))], idx, 1e9])
    ends = np.arange(t_q - perp_age_ms, Hm - 2 * HOUR_MS, -MIN_MS, dtype=np.int64)[::-1]
    close = 100_000.0 + 10.0 * np.arange(len(ends))
    perp = pd.Series(close, index=ends - MIN_MS)
    perp_t = float(close[-1])
    perp_H = float(close[ends <= Hm][-1])
    fit = HourFit(at=H, params=PLANTED, T={E0: (E0 - H).total_seconds() / (YEAR_MS / 1000)},
                  curve_inputs=({E0: F_H}, perp_H, {}), basis_index=basis)
    dm = market.DayMarket("BTC", DAY0, idx_t, idx_px, perp, perp.copy(), {H: fit})
    return dm, t_q, Ref(E=E0, F_H=F_H, idx=idx, basis=basis, perp_t=perp_t, perp_H=perp_H)


def _prints(rows) -> pd.DataFrame:
    """rows: (instrument, direction, t_ms, trade_id, price, mark_price, index_price)."""
    df = pd.DataFrame(rows, columns=["instrument_name", "direction", "timestamp", "trade_id", "price", "mark_price",
                                     "index_price"])
    df["amount"] = 1.0
    df["block_trade_id"] = None
    df["combo_id"] = None
    return df


def mark_case(age_min: float, mark_coin=None, itm_call: bool = False):
    """``(orders, dm, mb)``: a taker buy at P0 + ``age_min`` minutes on a call (K 105,000, or the ITM K 95,000),
    after one earlier print at P0 = 10:10 whose mark is PLANTED's price at F = 100,000 (or ``mark_coin``).

    The world is flat (``_flat_dm``): index, perp and every F_H(E) at 100,000. ``mb`` is built from the earlier
    print only, aligned to ``orders.names``.
    """
    K = 95_000.0 if itm_call else 105_000.0
    name = opt_name("BTC", E0, K, "C")
    T_p = (to_ms(E0) - P0) / YEAR_MS
    F0 = SPOT0["BTC"]
    m = float(black76.price_coin(F0, K, T_p, planted_iv(F0, K, T_p), "C")) if mark_coin is None else float(mark_coin)
    t = P0 + int(round(age_min * MIN_MS))
    earlier = _prints([(name, "sell", P0, "1", m, m, F0)])
    orders = flow.build_orders(_prints([(name, "buy", t, "2", 0.03, 0.5, F0)]))
    dm = _flat_dm()
    return orders, dm, fair.mark_book(earlier, dm, names=orders.names)


def planted_sigma(orders, i: int) -> float:
    """PLANTED's IV for order ``i``'s instrument at the mark_case print (time P0, F = 100,000)."""
    j = orders.inst[i]
    T_p = (int(orders.expiry[j]) - P0) / YEAR_MS
    return planted_iv(SPOT0["BTC"], float(orders.strike[j]), T_p)


def with_wild_data(dm, mb, orders, L_ms: int):
    """Copies of ``(dm, mb)`` with wild data that only a look-ahead could see, for every order at t, t_q = t - L:
    index prints at 10x the index in (t_q, t]; perp and USDC candles closing in (t_q, t] at 10x; fits at hours in
    (t_q, t] replaced by a different surface and forward; mark IVs of 5.0 in (t_q, t] on every instrument.

    Wild data in one order's (t_q, t] is ordinary past data for any later order with t_q' at or after it, so pass
    one order (or orders whose windows no later order can see)."""
    t = np.asarray(orders.t_ms, dtype=np.int64)
    tq = t - L_ms
    new_t = np.concatenate([np.linspace(a + 1, b, 5).astype(np.int64) for a, b in zip(tq, t, strict=True)])
    idx_t = np.concatenate([dm.idx_t, new_t])
    idx_px = np.concatenate([dm.idx_px, np.full(len(new_t), 10 * np.nanmax(dm.idx_px))])
    o = np.argsort(idx_t, kind="stable")

    def wild(series):
        s = series.copy()
        for a, b in zip(tq, t, strict=True):
            for start in range(int(a) - MIN_MS + 1, int(b) - MIN_MS + 1, 1_000):  # closes in (t_q, t]
                s.loc[start] = 10 * float(series.max())
        return s.sort_index()

    fits = dict(dm.fits)
    for a, b in zip(tq, t, strict=True):
        for H in range((int(a) // HOUR_MS + 1) * HOUR_MS, int(b) + 1, HOUR_MS):
            Ht = pd.Timestamp(H, unit="ms", tz="UTC")
            wild_params = SSVIParams({0.01: 0.04, 1.0: 4.0}, 0.5, 1.0, 0.3)
            fits[Ht] = HourFit(Ht, wild_params, {}, ({E0: 1e7}, 1e7, {}), 1.0)
    dm2 = replace(dm, idx_t=idx_t[o], idx_px=idx_px[o], perp=wild(dm.perp), usdc=wild(dm.usdc), fits=fits)
    t_ms, sigma = [], []
    for ta, sa in zip(mb.t_ms, mb.sigma, strict=True):
        tt = np.concatenate([ta, new_t])
        ss = np.concatenate([sa, np.full(len(new_t), 5.0)])
        k = np.argsort(tt, kind="stable")
        t_ms.append(tt[k])
        sigma.append(ss[k])
    return dm2, replace(mb, t_ms=t_ms, sigma=sigma)


# ---------------------------------------------------------------- fills and books (Tasks 6-8)

def fills_df(**cols) -> pd.DataFrame:
    """A fills frame: the given columns (equal-length lists), plus defaults for the ``Fill`` fields not given
    (``oid`` 0..n-1, ``inst`` 0, ``our_side`` +1, ``qty`` 1.0, ``price`` 0.01, ``kind`` "maker", ``fee_coin`` 0)."""
    n = len(next(iter(cols.values()))) if cols else 0
    base = {"t_ms": np.zeros(n, np.int64), "oid": np.arange(n), "inst": np.zeros(n, np.int64),
            "our_side": np.ones(n, np.int64), "qty": np.ones(n), "price": np.full(n, 0.01),
            "kind": ["maker"] * n, "fee_coin": np.zeros(n)}
    base.update({k: list(v) for k, v in cols.items()})
    return pd.DataFrame(base)


def random_books(n: int, seed: int, dts):
    """Yield ``n`` ``(book, mk0, mk1)``: a random ``optmm.book.Book`` (4-8 BTC options, expiries 1-90 days after
    t0 = 2025-03-03 10:00, qty in [-5, 5], a coin balance and a perp leg) with ``Mark``s at t0 and t0 + dt.

    ``dts`` cycles over the books: a pandas offset string ("1s", "37min", "1h") or "to_expiry" (t1 = the book's
    nearest expiry, so T1 = 0 there). Marks: S0 ~ 100,000, F = S exp(0.05 T), sigma = PLANTED's IV at F; mk1 moves
    S by up to 2% and every sigma by up to 3 vol points.

    Uses ``optmm.book``: ``Book(names, expiry, strike, kind)`` with ``expiry`` in ms (as ``Orders``) and ``kind``
    "C"/"P"; the marks come from ``book.make_mark(t_ms, S, F, sigma)`` (arrays aligned to the book, T floored at 0).
    """
    from optmm.book import Book

    rng = np.random.default_rng(seed)
    t0 = to_ms("2025-03-03 10:00")
    for j in range(n):
        m = int(rng.integers(4, 9))
        exp = to_ms("2025-03-03 08:00") + DAY_MS * rng.integers(1, 91, m)
        S0 = SPOT0["BTC"] * float(np.exp(rng.normal(0, 0.05)))
        K = np.round(S0 * np.exp(rng.normal(0, 0.15, m)) / 1000) * 1000
        kind = np.where(rng.random(m) < 0.5, "C", "P")
        names = [opt_name("BTC", pd.Timestamp(e, unit="ms", tz="UTC"), k, c) for e, k, c in zip(exp, K, kind,
                                                                                                  strict=True)]
        book = Book(names=names, expiry=exp.astype(np.int64), strike=K, kind=kind)
        for i in range(m):
            book.add_option(i, float(rng.uniform(-5, 5)), 0.0, t0)
        book.coin_balance = float(rng.uniform(-2, 2))
        book.perp_contracts = float(np.round(rng.uniform(-50_000, 50_000)))
        book.perp_entry = S0 * float(np.exp(rng.normal(0, 0.02)))
        dt = dts[j % len(dts)]
        t1 = int(exp.min()) if dt == "to_expiry" else t0 + int(pd.Timedelta(dt).value // 1_000_000)

        def mark(t, S, bump):
            T = np.maximum((exp - t) / YEAR_MS, 0.0)
            F = S * np.exp(BASIS * T)
            sig = np.array([planted_iv(f, k, max(tt, 1e-6)) for f, k, tt in zip(F, K, T, strict=True)]) + bump
            return book.make_mark(t, S, F, sig)

        S1 = S0 * float(np.exp(rng.uniform(-0.02, 0.02)))
        yield book, mark(t0, S0, 0.0), mark(t1, S1, rng.uniform(-0.03, 0.03, m))


def ledger_value_args(book, mk):
    """``(S, F_of, iv_of, t)`` for ``ledger.value_usd`` / ``ledger.hedge_delta`` on ``book.position()`` at ``mk``:
    F_of(expiry, S) and iv_of(instrument) read the mark's per-instrument arrays."""
    F_by = {}
    iv_by = {}
    for i, name in enumerate(book.names):
        ins = instruments.parse(name)
        F_by[ins.expiry] = float(mk.F[i])
        iv_by[(ins.expiry, ins.strike, ins.kind)] = float(mk.sigma[i])
    t = pd.Timestamp(int(mk.t_ms), unit="ms", tz="UTC")
    return mk.S, (lambda e, S: F_by[e]), (lambda ins: iv_by[(ins.expiry, ins.strike, ins.kind)]), t


# ---------------------------------------------------------------- the planted simulation day (Task 9)

PD_DAY = ts("2025-03-07")  # a Friday: the weekly 08:00 expiry pays the delivery fee
PD_E0 = ts("2025-03-07 08:00")  # expires on the day (seeded long ITM call)
PD_E1 = ts("2025-03-28 08:00")  # bucket 1 (seeded short put)
PD_E2 = ts("2025-04-25 08:00")  # bucket 2: every order
PD_PERP_PREM = 8e-4  # perp closes at S (1 + prem), so a hedge has P != S
PD_FUNDING_1H = 1.25e-5


def pd_spot(t_ms):
    """Planted spot: 100,000 (1 + 2% sin(2 pi (t - day) / 1 d)), elementwise."""
    t = np.asarray(t_ms, dtype=float)
    return SPOT0["BTC"] * (1 + 0.02 * np.sin(2 * np.pi * (t - to_ms(PD_DAY)) / DAY_MS))


def _pd_F(t_ms, e):
    """The planted forward of expiry ``e`` at t: S(t) exp(BASIS T)."""
    T = (to_ms(e) - np.asarray(t_ms, dtype=float)) / YEAR_MS
    return pd_spot(t_ms) * np.exp(BASIS * T)


def _pd_mark(name: str, t: int) -> float:
    """PLANTED's coin price of ``name`` at t, at the planted forward."""
    ins = instruments.parse(name)
    T = (to_ms(ins.expiry) - t) / YEAR_MS
    F = float(_pd_F(t, ins.expiry))
    return float(black76.price_coin(F, ins.strike, T, planted_iv(F, ins.strike, T), ins.kind))


def _pd_fit(H: pd.Timestamp, wild: bool = False) -> HourFit:
    """The hour's fit: PLANTED, E1 and E2 fitted, dated futures at the planted forwards, perp at S(H) (1 + prem).
    ``wild``: theta x 4 and every forward x 1.3 (what only a look-ahead could see)."""
    Hm = to_ms(H)
    params = PLANTED if not wild else SSVIParams({k: 4 * v for k, v in PLANTED.theta.items()}, PLANTED.rho,
                                                 PLANTED.eta, PLANTED.gamma)
    x = 1.3 if wild else 1.0
    fut = {e: x * float(_pd_F(Hm, e)) for e in (PD_E1, PD_E2) if e > H}
    T = {e: (e - H).total_seconds() / (YEAR_MS / 1000) for e in (PD_E1, PD_E2) if e > H}
    return HourFit(at=H, params=params, T=T, curve_inputs=(fut, float(pd_spot(Hm)) * (1 + PD_PERP_PREM), {}),
                   basis_index=float(pd_spot(Hm)))


class PlantedDay:
    """``day``, ``inp`` (``sim.DayInputs``) and the seeded positions ``seed`` [(name, qty)]; ``dm`` is ``inp.dm``."""

    def __init__(self, day, inp, seed):
        self.day, self.inp, self.seed = day, inp, seed

    @property
    def dm(self):
        return self.inp.dm

    def seed_book(self):
        """A ``Book`` holding ``seed`` (bought or sold a day earlier at the planted price, paid in coin)."""
        from optmm.book import Book

        names = [n for n, _ in self.seed]
        ins = [instruments.parse(n) for n in names]
        book = Book(names, np.array([to_ms(i.expiry) for i in ins], dtype=np.int64),
                    np.array([i.strike for i in ins], dtype=float), np.array([i.kind for i in ins], dtype="U1"))
        t = to_ms(PD_DAY) - DAY_MS
        for k, (n, q) in enumerate(self.seed):
            book.add_option(k, q, -q * _pd_mark(n, t), t)
        return book


def planted_day(outside=False, own_perturbed=False, drop_fit_hour=None, order_at=None, no_delivery=False,
                no_perp=False, gap_min=0, poison_after_end=False, orders="default", wild_edge=False, seed=None,
                day=PD_DAY):
    """A hand-built BTC day (2025-03-07) for the event loop, priced off PLANTED at ``pd_spot``.

    Market: index prints every 10 s (plus each print's own index), perp candles at S (1 + 8 bp), USDC at
    S x 0.9998, an hourly ``_pd_fit`` from 23:00 the day before to 00:00 the day after; delivery at S(08:00);
    hourly funding. Background prints: every hour at :00:30 a 0.1 taker buy at the planted price on every E1/E2
    instrument (inside any phantom spread, so they never fill; they feed marks and listing). Every instrument
    printed the day before (``prior_last``).

    Orders (E2, bucket 2), unless ``orders`` says otherwise:
      00:30:00.250 buy  C100k 0.6 through our ask (maker); 03:15:10.400 sell P95k 0.4 through our bid (maker);
      05:00:00.700 buy  C105k 0.3 below our bid (crossed); 10:20:00.000 buy C102k 0.5 (maker);
      14:00:00.300 sell C100k 1.0 (maker); 20:45:30.000 buy P98k 0.2 at the planted price (no fill).
    ``orders="fill_then_two"``: 13:10:00.000 buy C100k 1.0, 13:10:00.500 buy C104k 0.3, 13:10:01.500 buy C101k 1.0,
    all through our ask. ``orders="edge"``: one buy C100k 0.5 at 01:00:00.500.

    Variants: ``outside`` (every order at the planted price, no seed); ``own_perturbed`` (the first order's index x
    1.5 and mark x 2); ``drop_fit_hour`` (that hour's fit has no params and no curve, as A's no-curve hour);
    ``order_at`` ("HH:MM:SS.fff": an extra buy C102k 0.2 through our ask); ``no_delivery``; ``no_perp`` (no perp
    candles); ``gap_min`` (no index print, perp or USDC candle closing in [12:00, 12:00 + gap)); ``poison_after_end``
    (10x index prints and candles closing after 23:59:59, a wild 00:00 fit, a big order at 23:59:59.500);
    ``wild_edge`` (a wild 01:00 fit and 10x index prints in (00:59:59.5, 01:00:00.5]).
    ``seed`` (default: not ``outside``): long 5 C95k expiring 08:00, short 3 P100k on E1.
    ``day`` (default ``PD_DAY``): the same market on another date, for multi-day runs. ``orders="late"``: one buy
    C100k 1.0 through our ask at 23:59:59.600; ``orders="early"``: buys C100k 1.0 through our ask at 00:00:00.300 and
    00:00:00.700.
    """
    from optmm import fair, flow, market
    from optmm.sim import DayInputs

    D0 = to_ms(day)
    seed = (not outside) if seed is None else seed
    n2 = {K: opt_name("BTC", PD_E2, K, "C") for K in (100_000, 101_000, 102_000, 104_000, 105_000)}
    p2 = {K: opt_name("BTC", PD_E2, K, "P") for K in (95_000, 98_000)}
    n1 = opt_name("BTC", PD_E1, 100_000, "P")
    n0 = opt_name("BTC", PD_E0, 95_000, "C")
    rows = []  # (name, direction, t, amount, price, mark)

    def order(name, side, hms, amount, how):
        t = to_ms(f"{day.date()} {hms}")
        m = _pd_mark(name, t)
        if outside or how == "fair":
            p = m
        elif how == "through":  # past our quote on the taker's side: a buy well above, a sell well below
            p = m * 1.3 + 0.001 if side == "buy" else max(m * 0.7 - 0.001, 1e-4)
        else:  # "crossed": a buy printed well below our bid
            p = max(m * 0.7 - 0.001, 1e-4)
        rows.append((name, side, t, amount, round(p, 4), m))

    if orders == "default":
        order(n2[100_000], "buy", "00:30:00.250", 0.6, "through")
        order(p2[95_000], "sell", "03:15:10.400", 0.4, "through")
        order(n2[105_000], "buy", "05:00:00.700", 0.3, "crossed")
        order(n2[102_000], "buy", "10:20:00.000", 0.5, "through")
        order(n2[100_000], "sell", "14:00:00.300", 1.0, "through")
        order(p2[98_000], "buy", "20:45:30.000", 0.2, "fair")
    elif orders == "fill_then_two":
        order(n2[100_000], "buy", "13:10:00.000", 1.0, "through")
        order(n2[104_000], "buy", "13:10:00.500", 0.3, "through")
        order(n2[101_000], "buy", "13:10:01.500", 1.0, "through")
    elif orders == "late":
        order(n2[100_000], "buy", "23:59:59.600", 1.0, "through")
    elif orders == "early":
        order(n2[100_000], "buy", "00:00:00.300", 1.0, "through")
        order(n2[100_000], "buy", "00:00:00.700", 1.0, "through")
    elif orders == "edge":
        order(n2[100_000], "buy", "01:00:00.500", 0.5, "through")
    else:
        raise ValueError(orders)
    if order_at is not None:
        order(n2[102_000], "buy", order_at, 0.2, "through")
    if poison_after_end:
        order(n2[100_000], "buy", "23:59:59.500", 5.0, "through")
    first_t = min(r[2] for r in rows)  # the day's first taker order (before the background prints are added)
    bg_names = [*n2.values(), *p2.values(), n1]
    for h in range(24):
        t = D0 + h * HOUR_MS + 30_000
        for nm in bg_names:
            m = _pd_mark(nm, t)
            rows.append((nm, "buy", t, 0.1, round(m, 4), m))
    rows.sort(key=lambda r: r[2])
    df = pd.DataFrame(rows, columns=["instrument_name", "direction", "timestamp", "amount", "price", "mark_price"])
    df["index_price"] = pd_spot(df["timestamp"].to_numpy())
    df["trade_id"] = [str(400_000_000 + k) for k in range(len(df))]
    df["block_trade_id"] = None
    df["combo_id"] = None
    if own_perturbed:
        k = int(np.flatnonzero(df["timestamp"].to_numpy() == first_t)[0])
        df.loc[k, "index_price"] *= 1.5
        df.loc[k, "mark_price"] *= 2.0

    lo, hi = D0 - 2 * HOUR_MS, D0 + DAY_MS
    gap = (D0 + 12 * HOUR_MS, D0 + 12 * HOUR_MS + gap_min * MIN_MS)
    grid = np.arange(lo, hi, 10_000, dtype=np.int64)
    idx_t = np.concatenate([grid, df["timestamp"].to_numpy(np.int64)])
    idx_px = np.concatenate([pd_spot(grid), df["index_price"].to_numpy(float)])
    starts = np.arange(lo, hi, MIN_MS, dtype=np.int64)
    perp = pd.Series(pd_spot(starts + MIN_MS) * (1 + PD_PERP_PREM), index=starts)
    usdc = pd.Series(pd_spot(starts + MIN_MS) * 0.9998, index=starts)
    if gap_min:
        keep = (idx_t < gap[0]) | (idx_t >= gap[1])
        idx_t, idx_px = idx_t[keep], idx_px[keep]
        ends = starts + MIN_MS
        ck = (ends < gap[0]) | (ends >= gap[1])
        perp, usdc = perp[ck], usdc[ck]
    if no_perp:
        perp = pd.Series(dtype=float)
    end = D0 + DAY_MS - 1000
    if wild_edge:
        t1 = D0 + HOUR_MS + 500
        w = np.linspace(t1 - 1000 + 1, t1, 5).astype(np.int64)
        idx_t = np.concatenate([idx_t, w])
        idx_px = np.concatenate([idx_px, np.full(len(w), 10 * SPOT0["BTC"])])
    if poison_after_end:
        w = np.array([end + 1, end + 500, end + 999], dtype=np.int64)
        idx_t = np.concatenate([idx_t, w])
        idx_px = np.concatenate([idx_px, np.full(len(w), 10 * SPOT0["BTC"])])
        late = perp.index.to_numpy() + MIN_MS > end
        perp = perp.where(~late, 10 * perp)
        usdc = usdc.where(~late, 10 * usdc)
    o = np.argsort(idx_t, kind="stable")
    idx_t, idx_px = idx_t[o], idx_px[o]
    fits = {day + pd.Timedelta(hours=h): _pd_fit(day + pd.Timedelta(hours=h)) for h in range(-1, 25)}
    if drop_fit_hour is not None:
        H = day + pd.Timedelta(hours=drop_fit_hour)
        fits[H] = HourFit(H, None, {}, None, fits[H].basis_index)
    if wild_edge:
        H = day + pd.Timedelta(hours=1)
        fits[H] = _pd_fit(H, wild=True)
    if poison_after_end:
        H = day + pd.Timedelta(hours=24)
        fits[H] = _pd_fit(H, wild=True)
    dm = market.DayMarket("BTC", day, idx_t, idx_px, perp, usdc, fits)
    orders_ = flow.build_orders(df, include_combos=True)
    mb = fair.mark_book(df, dm, names=orders_.names)
    print_t = flow.print_times(df)
    prior = {n: D0 - 3 * HOUR_MS for n in orders_.names}
    delivery = pd.DataFrame({"date": pd.Series([], dtype=str), "delivery_price": pd.Series([], dtype=float)}) \
        if no_delivery else pd.DataFrame({"date": [str(day.date())],
                                          "delivery_price": [float(pd_spot(to_ms(day) + 8 * HOUR_MS))]})
    hrs = D0 + HOUR_MS * np.arange(24, dtype=np.int64)
    funding = pd.DataFrame({"timestamp": hrs, "interest_1h": PD_FUNDING_1H})
    inp = DayInputs(orders_, dm, mb, print_t, prior, delivery, funding)
    return PlantedDay(day, inp, [(n0, 5.0), (n1, -3.0)] if seed else [])
