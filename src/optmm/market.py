"""One day's underlying: index prints, perp and USDC closes, and the hourly reference fits.

The quote forward at t (callers pass t = t_q = order time - L) with H = floor_hour(t) and F_H(e) from H's fit:

- ``"index"``: the last non-block option print at or before t is at most 60 s old:
  ``F_H(e) * index(t) / basis_index``, ``basis_index`` being the index of the last print at or before H.
- ``"perp"``: otherwise, unless stale: ``F_H(e) * perp(t) / perp(H)``, perp(t) the close of the last 1-minute
  candle fully closed by t (A's convention).
- ``"stale"`` (NaN): neither a print nor a perp candle close in the last 300 s, or no fit / curve / perp anchor.

Everything here reads only data time-stamped at or before t, and never the ``iv`` field.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from volsurface import snapshot, store

from optmm import fits, flow, lock

HOUR_MS = 3_600_000
INDEX_FRESH_MS = 60_000
STALE_MS = 300_000


@dataclass
class DayMarket:
    """``idx_t``/``idx_px``: non-block option prints (combo legs included) from day - 2h, sorted by time.
    ``perp``/``usdc``: 1-minute closes indexed by candle start (ms), from day - 2h. ``fits``: H -> HourFit from the
    previous 23:00 to the next 00:00 (to 23:00 on a split's terminal day)."""

    currency: str
    day: pd.Timestamp
    idx_t: np.ndarray
    idx_px: np.ndarray
    perp: pd.Series
    usdc: pd.Series
    fits: dict


def floor_hour(t_ms) -> pd.Timestamp:
    return pd.Timestamp(int(t_ms) // HOUR_MS * HOUR_MS, unit="ms", tz="UTC")


def _day_end(day: pd.Timestamp, terminal: bool) -> pd.Timestamp:
    """The last instant read for a day: 23:59:59.999, or 23:59:59 on a terminal day (B's split ends are :59)."""
    return day + (pd.Timedelta(hours=23, minutes=59, seconds=59) if terminal else pd.Timedelta(days=1, milliseconds=-1))


def load_day(currency: str, day, cache, terminal: bool = False) -> DayMarket:
    """Lock-checked; prints and candles from day - 2h to the day end; fits through ``fits.hour_fit``."""
    day = fits._utc(day).normalize()
    lo, hi = day - pd.Timedelta(hours=2), _day_end(day, terminal)
    last_H = day + pd.Timedelta(hours=23 if terminal else 24)
    lock.check(lo, max(hi, last_H))
    tr = flow.load_trades(currency, lo, hi)
    if tr.empty:
        idx_t, idx_px = np.zeros(0, np.int64), np.zeros(0)
    else:
        o = np.argsort(tr["timestamp"].to_numpy(np.int64), kind="stable")
        idx_t = tr["timestamp"].to_numpy(np.int64)[o]
        idx_px = tr["index_price"].to_numpy(float)[o]
    perp = snapshot.perp_series(store.load_candles(f"{currency}-PERPETUAL", lo, hi))
    usdc = snapshot.perp_series(store.load_candles(f"{currency}_USDC", lo, hi))
    hours = pd.date_range(day - pd.Timedelta(hours=1), last_H, freq="h")
    return DayMarket(currency, day, idx_t, idx_px, perp, usdc, {H: fits.hour_fit(currency, H, cache) for H in hours})


def fit_for(dm: DayMarket, t_ms, strict: bool) -> fits.HourFit | None:
    """The fit at floor_hour(t) if it has SSVI params, else None (strict); non-strict walks back to the last fit
    with params (valuation holds it; the caller counts the stale hour)."""
    H = floor_hour(t_ms)
    f = dm.fits.get(H)
    if f is not None and f.params is not None:
        return f
    if strict:
        return None
    for h in sorted((h for h in dm.fits if h < H), reverse=True):
        if dm.fits[h].params is not None:
            return dm.fits[h]
    return None


def _last(arr_t: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Index of the last element of sorted ``arr_t`` at or before each t (-1 if none)."""
    return np.searchsorted(arr_t, t, side="right") - 1


def _perp_arrays(dm: DayMarket) -> tuple[np.ndarray | None, np.ndarray | None]:
    """``(candle ends, closes)`` of ``dm.perp`` as arrays, cached on ``dm`` for that very Series (None if empty)."""
    c = dm.__dict__.get("_perp_np")
    if c is None or c[0] is not dm.perp:
        p = dm.perp
        arrs = (None, None) if p is None or p.empty else (p.index.to_numpy(np.int64) + 60_000,
                                                          p.to_numpy(dtype=float))
        c = (p, *arrs)
        dm.__dict__["_perp_np"] = c
    return c[1], c[2]


def forwards(dm: DayMarket, t_ms, expiry_ms) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised quote forward: per (t, expiry) pair, ``(F, source)`` with source in {index, perp, stale}."""
    t = np.atleast_1d(np.asarray(t_ms, dtype=np.int64))
    e = np.broadcast_to(np.asarray(expiry_ms, dtype=np.int64), t.shape)
    H = t // HOUR_MS * HOUR_MS
    i = _last(dm.idx_t, t)
    has_idx = i >= 0
    if len(dm.idx_t):
        idx_age = np.where(has_idx, t - dm.idx_t[np.clip(i, 0, None)], np.iinfo(np.int64).max)
        idx_now = np.where(has_idx, dm.idx_px[np.clip(i, 0, None)], np.nan)
    else:  # a day without option prints: the perp or stale path
        idx_age = np.full(t.shape, np.iinfo(np.int64).max)
        idx_now = np.full(t.shape, np.nan)
    ends, close = _perp_arrays(dm)
    if ends is None:
        p_t = p_H = np.full(t.shape, np.nan)
        perp_age = np.full(t.shape, np.iinfo(np.int64).max)
    else:  # snapshot.perp_at on the cached arrays: the close of the last candle fully closed by t
        j = _last(ends, t)
        p_t = np.where(j >= 0, close[np.clip(j, 0, None)], np.nan)
        jH = _last(ends, H)
        p_H = np.where(jH >= 0, close[np.clip(jH, 0, None)], np.nan)
        perp_age = np.where(j >= 0, t - ends[np.clip(j, 0, None)], np.iinfo(np.int64).max)
    F_H = np.full(t.shape, np.nan)
    basis = np.full(t.shape, np.nan)
    for h in np.unique(H):
        fit = dm.fits.get(pd.Timestamp(int(h), unit="ms", tz="UTC"))
        if fit is None:
            continue
        m = H == h
        basis[m] = fit.basis_index
        c = fits.curve(fit)
        for ex in np.unique(e[m]):
            F_H[m & (e == ex)] = c(int(ex))[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        f_idx = F_H * idx_now / basis
        f_perp = F_H * p_t / p_H
    use_idx = (idx_age <= INDEX_FRESH_MS) & np.isfinite(f_idx) & (basis > 0)
    use_perp = ~use_idx & ((idx_age <= STALE_MS) | (perp_age <= STALE_MS)) & np.isfinite(f_perp) & (p_H > 0)
    F = np.where(use_idx, f_idx, np.where(use_perp, f_perp, np.nan))
    src = np.where(use_idx, "index", np.where(use_perp, "perp", "stale"))
    return F, src


def fwd_at(dm: DayMarket, t_ms, expiries) -> tuple[np.ndarray, str]:
    """Quote forwards at one time t for ``expiries`` (Timestamps or ms), and their common source."""
    e = np.array([int(fits._expiry_ts(x).value // 1_000_000) for x in expiries], dtype=np.int64)
    n = len(e)
    F, src = forwards(dm, np.full(max(n, 1), int(t_ms), dtype=np.int64), e if n else np.zeros(1, np.int64))
    return F[:n], str(src[0])  # one t: the source is the same for every expiry


def spot_at(dm: DayMarket, t_ms) -> float:
    """S at t: the last index print if at most 60 s old, else the last USDC close fully closed by t, else the last
    index print at any age; NaN with none."""
    t = int(t_ms)
    i = _last(dm.idx_t, np.array([t]))[0]
    if i >= 0 and t - dm.idx_t[i] <= INDEX_FRESH_MS:
        return float(dm.idx_px[i])
    u = snapshot.perp_at(dm.usdc, t)[0]
    if np.isfinite(u):
        return float(u)
    return float(dm.idx_px[i]) if i >= 0 else float("nan")
