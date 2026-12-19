"""Markouts of the fills and the leave-out reference refits.

All three markouts are on the book's position, so they use the signed size ``our_side * qty`` (``Fill.qty`` is
unsigned; our sells get the opposite sign). With ``rho = S / F`` at the fill:

- delta, ``mo_d{h}`` (h in minutes): ``sq * delta_ref * (F(t + h) - F(t)) * rho``; ``F(t + h)`` is the quote forward
  of ``market.forwards`` at t + h. NaN if t + h is past the split end (counted in ``truncated``).
- theta at constant sigma, ``mo_th{j}``, and vol, ``mo_vol{j}``, at the j-th hourly fit after the fill (H_j =
  floor_hour(t) + j hours, j = 1, 2), the forward held at F(t):
  ``sq * (C(T_Hj, s_t) - C(T_t, s_t)) * rho`` and ``sq * (C(T_Hj, s_LO) - C(T_Hj, s_t)) * rho``, where C is
  ``ledger.option_usd``, s_t the reference sigma at the fill and s_LO the sticky-strike sigma of H_j's fit built
  without the filled order's own prints (``leaveout_fit``). NaN if H_j is past the last fit the split holds.
  At T_Hj <= 0 the option is at its intrinsic, so the vol term is 0.

A leave-out refit at H is needed only when the order's time t is in [H - 1h, H] (the print window and the parity
window) or in [D - 1d, D], D = H.normalize() (the day proxy and the parity at D); otherwise the normal fit is
reused. For j = 1 that is always; for j = 2 only for a fill from 22:00 on (H_2 is then in the next day).
Refits cost about 1 s each, so ``compute`` makes at most one per (H_j, order) and the cache is keyed the same way.
With ``leaveout=True`` the theta and vol markouts are computed only for fills whose taker order is in the fixed 5%
sample ``lo_sampled(oid)`` (design amendment C); the others get NaN there, and the column ``lo_sampled`` says which.
The sample depends on the order id only, so every configuration shares it (and the (H, oid) refit cache).

The fills frame needs: ``t_ms, oid, tids, our_side, qty, S, F, T, strike, expiry`` (ms or Timestamp),
``sigma_ref, delta_ref`` and the option kind in ``opt_kind`` ("C"/"P"; ``kind`` is read only if it holds "C"/"P",
because ``Fill.kind`` is maker/crossed).
"""

import hashlib
import pickle
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from volsurface.ledger import option_usd, year_frac

from optmm import fits, lock, market

MIN_MS = 60_000
DAY_MS = 86_400_000
HORIZONS = (1, 5, 60)
HOURS = (1, 2)
COLS = (*(f"mo_d{h}" for h in HORIZONS), *(f"mo_th{j}" for j in HOURS), *(f"mo_vol{j}" for j in HOURS))


LO_SAMPLE_MOD = 20  # 1 in 20 taker orders: the 5% leave-out sample


def lo_sampled(oid) -> bool:
    """True if taker order ``oid`` is in the deterministic 5% leave-out sample."""
    return int(hashlib.sha256(str(int(oid)).encode()).hexdigest(), 16) % LO_SAMPLE_MOD == 0


def _signed(fills: pd.DataFrame) -> np.ndarray:
    return fills["our_side"].to_numpy(float) * fills["qty"].to_numpy(float)


def _expiry_ms(fills: pd.DataFrame) -> np.ndarray:
    return np.array([int(fits._expiry_ts(e).value // 1_000_000) for e in fills["expiry"]], dtype=np.int64)


def _opt_kind(fills: pd.DataFrame) -> np.ndarray:
    c = "opt_kind" if "opt_kind" in fills.columns else "kind"
    k = fills[c].to_numpy()
    if not np.isin(k, ["C", "P"]).all():
        raise ValueError("the fills frame needs the option kind ('C'/'P') in column opt_kind")
    return k


def _delta(fills, F_at, end_ms, horizons):
    sq, d, S, F0 = _signed(fills), *(fills[c].to_numpy(float) for c in ("delta_ref", "S", "F"))
    t = fills["t_ms"].to_numpy(np.int64)
    args = (_expiry_ms(fills),) if "expiry" in fills.columns else ()
    out, trunc = {}, np.zeros(len(fills), bool)
    for h in horizons:
        t1 = t + h * MIN_MS
        ok = t1 <= end_ms
        trunc |= ~ok
        col = np.full(len(fills), np.nan)
        if ok.any():
            F1 = np.broadcast_to(np.asarray(F_at(t1[ok], *(a[ok] for a in args)), dtype=float), (int(ok.sum()),))
            with np.errstate(divide="ignore", invalid="ignore"):
                col[ok] = sq[ok] * d[ok] * (F1 - F0[ok]) * S[ok] / F0[ok]
        out[f"mo_d{h}"] = col
    return out, trunc


def delta(fills: pd.DataFrame, F_at: Callable, end_ms, horizons=HORIZONS) -> pd.DataFrame:
    """``mo_d{h}`` = ``our_side * qty * delta_ref * (F(t + h min) - F(t)) * S / F``, NaN past ``end_ms``.

    ``F_at(t_ms_array)`` (or ``F_at(t_ms_array, expiry_ms_array)`` when the frame has an ``expiry`` column) returns
    the quote forwards at those times. ``F(t)`` is the fill's own ``F``. ``attrs["truncated"]`` counts the fills with
    a NaN from the split end."""
    out, trunc = _delta(fills, F_at, end_ms, horizons)
    res = pd.DataFrame(out, index=fills.index)
    res.attrs["truncated"] = int(trunc.sum())
    return res


def _theta_vol(fills, fit_at, end_H):
    end_H = fits._utc(end_H)
    n = len(fills)
    sq = _signed(fills)
    t = fills["t_ms"].to_numpy(np.int64)
    S, F, T0, K, s0 = (fills[c].to_numpy(float) for c in ("S", "F", "T", "strike", "sigma_ref"))
    kind = _opt_kind(fills)
    exp = [fits._expiry_ts(e) for e in fills["expiry"]]
    out = {f"mo_{k}{j}": np.full(n, np.nan) for k in ("th", "vol") for j in HOURS}
    trunc = np.zeros(n, bool)
    for i, row in enumerate(fills.itertuples(index=False)):
        h0 = market.floor_hour(t[i])
        rho = S[i] / F[i]
        for j in HOURS:
            H = h0 + j * fits.HOUR
            if H > end_H:
                trunc[i] = True
                continue
            T_H = year_frac(exp[i], H)
            c_t = option_usd(F[i], K[i], T0[i], s0[i], kind[i])
            c_h = option_usd(F[i], K[i], T_H, s0[i], kind[i])
            out[f"mo_th{j}"][i] = sq[i] * (c_h - c_t) * rho
            if T_H <= 0:
                out[f"mo_vol{j}"][i] = 0.0  # intrinsic at H_j: sigma is irrelevant
                continue
            fit = fit_at(H, row)
            if fit is None or fit.params is None:
                continue
            s_lo = float(fits.ssvi_iv(fit, exp[i], [K[i]])[0])
            out[f"mo_vol{j}"][i] = sq[i] * (option_usd(F[i], K[i], T_H, s_lo, kind[i]) - c_h) * rho
    return out, trunc


def theta_vol(fills: pd.DataFrame, fit_at: Callable, end_H) -> pd.DataFrame:
    """``mo_th{j}`` and ``mo_vol{j}`` for j = 1, 2 (formulas in the module docstring).

    ``fit_at(H, row)`` returns the leave-out ``HourFit`` of hour H for the fills row ``row`` (a namedtuple of the
    frame's columns); it is called only for H that the markout needs. A fill whose H_j is after ``end_H`` gets NaN
    there and is counted in ``attrs["truncated"]``."""
    out, trunc = _theta_vol(fills, fit_at, end_H)
    res = pd.DataFrame(out, index=fills.index)
    res.attrs["truncated"] = int(trunc.sum())
    return res


def leaveout_fit(currency: str, H, oid, tids, t_ms, cache) -> fits.HourFit:
    """The reference fit at H without the taker order's prints (``tids``), cached at
    ``{cache}/leaveout/{H:%Y%m%dT%H}_{oid}.pkl``. Unless ``t_ms`` lies in [H - 1h, H] or [D - 1d, D] (D =
    H.normalize(); both closed) the order's prints are not among the fit's inputs and ``hour_fit`` is returned."""
    H = fits._utc(H)
    D = H.normalize()
    t = pd.Timestamp(int(t_ms), unit="ms", tz="UTC")
    if not (H - fits.HOUR <= t <= H or D - fits.DAY <= t <= D):
        return fits.hour_fit(currency, H, cache)
    lock.check(H - fits.DAY, H)
    f = Path(cache) / "leaveout" / f"{H:%Y%m%dT%H}_{oid}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    fit = fits.build_hour(currency, H, tids, cache)
    fits._dump(f, fit)
    return fit


class _Markets:
    """Day markets for the forward lookups, at most three held (a markout reaches into the next day)."""

    def __init__(self, currency, cache, end: pd.Timestamp):
        self.currency, self.cache, self.end = currency, cache, end
        self.days: dict[int, market.DayMarket] = {}

    def _dm(self, day_ms: int) -> market.DayMarket:
        if day_ms not in self.days:
            if len(self.days) >= 3:
                self.days.pop(next(iter(self.days)))
            day = pd.Timestamp(day_ms, unit="ms", tz="UTC")
            self.days[day_ms] = market.load_day(self.currency, day, self.cache, terminal=day == self.end.normalize())
        return self.days[day_ms]

    def forward(self, t_ms, expiry_ms) -> np.ndarray:
        t = np.asarray(t_ms, dtype=np.int64)
        e = np.asarray(expiry_ms, dtype=np.int64)
        out = np.full(len(t), np.nan)
        day = t // DAY_MS * DAY_MS
        for d in np.unique(day):
            m = day == d
            out[m] = market.forwards(self._dm(int(d)), t[m], e[m])[0]
        return out


def compute(fills: pd.DataFrame, currency: str, cache, split: str, leaveout: bool) -> pd.DataFrame:
    """All markouts (``COLS``) of ``fills``, indexed as ``fills``.

    The split end is ``lock.split_end(split)`` (the forward split ends at its last fill's day). Nothing is read past
    it: delta markouts there are NaN, theta/vol markouts need an H_j at or before ``floor_hour(end)``, and
    ``attrs["truncated"]`` counts the fills with any such NaN. ``leaveout=True`` takes sigma_LO from
    ``leaveout_fit`` (a refit without the order's prints, at most one per (H_j, order)) for the sampled orders only
    and adds the boolean column ``lo_sampled`` (theta and vol markouts NaN where False); ``False`` uses the normal
    ``hour_fit`` for every fill."""
    cols = pd.DataFrame(np.nan, index=fills.index, columns=list(COLS))
    if fills.empty:
        if leaveout:
            cols["lo_sampled"] = np.zeros(0, bool)
        cols.attrs["truncated"] = 0
        return cols
    t = fills["t_ms"].to_numpy(np.int64)
    last = pd.Timestamp(int(t.max()), unit="ms", tz="UTC") if split == "forward" else None
    end = lock.split_end(split, last)
    end_ms = int(end.value // 1_000_000)
    mk = _Markets(currency, cache, end)
    d, tr_d = _delta(fills, mk.forward, end_ms, HORIZONS)
    memo: dict = {}

    def fit_at(H, row):
        if not leaveout:
            return fits.hour_fit(currency, H, cache)
        key = (H, row.oid)
        if key not in memo:
            memo[key] = leaveout_fit(currency, H, row.oid, row.tids, row.t_ms, cache)
        return memo[key]

    if leaveout:
        samp = np.array([lo_sampled(x) for x in fills["oid"]], dtype=bool)
        tv, tr_t = _theta_vol(fills[samp], fit_at, market.floor_hour(end_ms))
        for k, v in tv.items():
            full = np.full(len(fills), np.nan)
            full[samp] = v
            tv[k] = full
        tr = np.zeros(len(fills), bool)
        tr[samp] = tr_t
        tr_t = tr
    else:
        tv, tr_t = _theta_vol(fills, fit_at, market.floor_hour(end_ms))
    for k, v in {**d, **tv}.items():
        cols[k] = v
    if leaveout:
        cols["lo_sampled"] = samp
    cols.attrs["truncated"] = int((tr_d | tr_t).sum())
    return cols
