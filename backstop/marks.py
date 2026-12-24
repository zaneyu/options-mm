"""Real marks from Deribit's public prints.

Every option print carries the exchange's own mark price, the index and the trade's implied vol. That gives, with no
order-book data: the forward of each expiry, the mark vol of the traded option, and from those a mark for every listed
strike every half hour. Each value uses only prints at or before its own time.
"""

import glob
import math

import numpy as np
import pandas as pd
from numba import njit, prange

YEAR_MS = 365 * 86_400_000
STEP = 1_800_000  # grid of 30 minutes; expiries (08:00 UTC) fall on it
LATENCY_MS = 1_000
WINDOW_MS = 3 * 3_600_000
COLS = ["timestamp", "trade_seq", "instrument_name", "direction", "price", "mark_price", "index_price", "amount", "iv",
        "expiry", "strike", "opt_kind", "block_trade_id", "combo_id"]


@njit
def _cdf(x):
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


@njit
def value(S, K, T, vol, call):
    """USD value and spot delta of an inverse option. K is the strike divided by forward/index, so S is the index."""
    sd = vol * math.sqrt(T)
    d1 = math.log(S / K) / sd + 0.5 * sd
    if call:
        return S * _cdf(d1) - K * _cdf(d1 - sd), _cdf(d1)
    return K * _cdf(sd - d1) - S * _cdf(-d1), _cdf(d1) - 1.0


@njit
def implied(P, S, K, T, call):
    """Implied vol per row, NaN where the price has no time value to invert."""
    out = np.full(len(P), np.nan)
    for i in range(len(P)):
        lo, hi = 0.01, 8.0
        if T[i] <= 0 or P[i] <= value(S[i], K[i], T[i], lo, call[i])[0] or P[i] >= value(S[i], K[i], T[i], hi, call[i])[0]:
            continue
        for _ in range(45):
            m = 0.5 * (lo + hi)
            if value(S[i], K[i], T[i], m, call[i])[0] > P[i]:
                hi = m
            else:
                lo = m
        out[i] = 0.5 * (lo + hi)
    return out


@njit
def forward_ratio(p, S, K, T, vol, call):
    """Forward / index solved from each trade's own price and the implied vol the exchange printed for it."""
    out = np.full(len(p), np.nan)
    for i in range(len(p)):
        if T[i] < 0.5 / 365 or not vol[i] > 0 or abs(math.log(S[i] / K[i])) > 1.2 * vol[i] * math.sqrt(T[i]):
            continue
        lo, hi = 0.85 * S[i], 1.2 * S[i]
        for _ in range(40):
            m = 0.5 * (lo + hi)
            if (value(m, K[i], T[i], vol[i], call[i])[0] / m > p[i]) == call[i]:
                hi = m
            else:
                lo = m
        r = 0.5 * (lo + hi) / S[i]
        if 0.87 < r < 1.17:
            out[i] = r
    return out


@njit
def values(S, K, T, vol, call):
    v, d = np.full(len(S), np.nan), np.full(len(S), np.nan)
    for i in range(len(S)):
        if T[i] > 0 and vol[i] > 0:
            v[i], d[i] = value(S[i], K[i], T[i], vol[i], call[i])
    return v, d


@njit
def _previous(code, t, vol, near, far):
    """Vol on the instrument's last print at least ``near`` and at most ``far`` ms earlier; rows sorted by code, time."""
    out, k = np.full(len(t), np.nan), 0
    for i in range(len(t)):
        if i == 0 or code[i] != code[i - 1]:
            k = i
        while k < i and t[k] <= t[i] - near:
            k += 1
        if k > 0 and code[k - 1] == code[i] and t[i] - far <= t[k - 1] <= t[i] - near:
            out[i] = vol[k - 1]
    return out


def load_prints(root, start: str, end: str) -> pd.DataFrame:
    """Screen prints of [start, end], sorted by time, with the fair value a quoter would have used one second earlier.

    ``fair`` is the mark vol stamped on the print applied to the index one second before it. ``fair_old`` uses only the
    vol stamped on the option's previous print, 1 second to 10 minutes earlier, and is missing when there is none. ``root`` is the store
    written by ``volsurface.download``.
    """
    files = sorted((f for f in glob.glob(f"{root}/*/trades/BTC/option/*.parquet") if start <= f[-18:-8] <= end),
                   key=lambda f: f[-18:-8])
    d = pd.concat([pd.read_parquet(f, columns=COLS) for f in files], ignore_index=True).sort_values("timestamp")
    all_t, all_S = d["timestamp"].to_numpy(), d["index_price"].to_numpy()
    d = d[d["block_trade_id"].isna() & d["combo_id"].isna() & d["expiry"].notna()]
    d = d.sort_values(["timestamp", "trade_seq"], kind="stable")
    t, S, k0 = d["timestamp"].to_numpy(), d["index_price"].to_numpy(), d["strike"].to_numpy()
    call, p = (d["opt_kind"] == "C").to_numpy(), d["price"].to_numpy()
    texp = d["expiry"].dt.tz_localize(None).astype("datetime64[ms]").astype("int64").to_numpy()
    T = (texp - t) / YEAR_MS
    z = pd.DataFrame({"texp": texp, "t": t, "r": forward_ratio(p, S, k0, T, d["iv"].to_numpy() / 100, call)})
    seen = z[z["r"].notna()].copy()
    seen["fwd"] = seen.groupby("texp")["r"].transform(lambda x: x.rolling(31, min_periods=5).median())
    fwd = pd.merge_asof(z[["texp", "t"]], seen[["texp", "t", "fwd"]].dropna(), on="t", by="texp",
                        allow_exact_matches=False)["fwd"].fillna(1.0).to_numpy()
    mark = d["mark_price"].to_numpy()
    vol = implied(mark * S, S, k0 / fwd, T, call)
    j = np.searchsorted(all_t, t - LATENCY_MS, side="right") - 1
    before = np.where(j >= 0, all_S[np.maximum(j, 0)], np.nan)
    v, _ = values(before, k0 / fwd, T, vol, call)
    _, delta = values(S, k0 / fwd, T, vol, call)
    names = d["instrument_name"].astype("category")
    code = names.cat.codes.to_numpy()
    r = np.lexsort((np.arange(len(t)), code))
    old = np.empty(len(t))
    old[r] = _previous(code[r], t[r], vol[r], LATENCY_MS, 600_000)
    w, _ = values(before, k0 / fwd, T, old, call)
    return pd.DataFrame({"t": t, "name": names.to_numpy(), "texp": texp, "k": k0,
                         "call": call, "side": np.where(d["direction"] == "buy", 1, -1), "S": S, "fwd": fwd, "T": T,
                         "vol": vol, "price": p, "mark": mark, "amount": d["amount"].to_numpy(), "fair": v / before, "fair_old": w / before,
                         "delta": delta})


@njit(parallel=True)
def _smooth(ptr, et, ek, ev, sptr, sk, texp, g0, ng, out):
    """Local-linear fit of mark vol in log strike, per expiry and grid time, over the trailing window."""
    for e in prange(len(ptr) - 1):
        a, b = ptr[e], ptr[e + 1]
        lo = hi = a
        for g in range(ng):
            u = g0 + g * STEP
            if u >= texp[e]:
                break
            while hi < b and et[hi] <= u:
                hi += 1
            while lo < hi and et[lo] < u - WINDOW_MS:
                lo += 1
            if hi - lo < 3:
                continue
            sd = 0.5 * math.sqrt((texp[e] - u) / YEAR_MS)
            for r in range(sptr[e], sptr[e + 1]):
                sw = sx = sy = sxx = sxy = 0.0
                near = 9.0
                for j in range(max(lo, hi - 600), hi):
                    x = (ek[j] - sk[r]) / sd
                    if abs(x) > 0.8:
                        continue
                    near = min(near, abs(x))
                    w = math.exp(-6 * abs(x) - (u - et[j]) / 9e5)
                    sw += w
                    sx += w * x
                    sy += w * ev[j]
                    sxx += w * x * x
                    sxy += w * x * ev[j]
                if sw <= 0 or near > 0.35:
                    continue
                mx, my = sx / sw, sy / sw
                slope = (sxy / sw - mx * my) / (sxx / sw - mx * mx + 4e-4)
                out[r, g] = my - max(-1.0, min(1.0, slope)) * mx


@njit(parallel=True)
def _value_grid(vol, own, k, call, texp, fwd, g0, S, settle, V, D):
    n, ng = vol.shape
    for r in prange(n):
        last = np.nan
        for g in range(ng):
            u = g0 + g * STEP
            if u >= texp[r]:
                if u < texp[r] + STEP:
                    V[r, g] = max(settle[r] - k[r], 0.0) if call[r] else max(k[r] - settle[r], 0.0)
                break
            if not np.isnan(vol[r, g]):
                last = vol[r, g]
            elif not np.isnan(own[r, g]):
                last = own[r, g]
            if not np.isnan(last):
                V[r, g], D[r, g] = value(S[g], k[r] / fwd[r, g], (texp[r] - u) / YEAR_MS, max(last, 0.05), call[r])


def value_grid(o: pd.DataFrame, end_ms: int, keep=None):
    """(grid times, index, instruments, USD values, deltas). The value at the expiry step is the payoff on the mean
    index of the last 30 minutes, which is how Deribit settles. ``o["row"]`` is set to the instrument's row.
    ``keep`` (one flag per print) limits the instruments valued to those it marks; every print still informs the marks."""
    g0 = int(o["t"].min() // 86_400_000 * 86_400_000)
    ng = int((end_ms - g0) // STEP)
    grid = g0 + np.arange(ng) * STEP
    t, idx = o["t"].to_numpy(), o["S"].to_numpy()
    j = np.searchsorted(t, grid, side="right") - 1
    S = idx[np.maximum(j, 0)]
    q = o[o["vol"].notna() & (o["texp"] > o["t"])].sort_values(["texp", "t"], kind="stable")
    ex, ptr = np.unique(q["texp"], return_index=True)
    want = q if keep is None else q[np.asarray(keep)[q.index.to_numpy()]]
    st = want[["texp", "k"]].drop_duplicates().sort_values(["texp", "k"]).reset_index(drop=True)
    sptr = np.searchsorted(st["texp"].to_numpy(), ex, side="left")
    vol = np.full((len(st), ng), np.nan, np.float32)
    _smooth(np.r_[ptr, len(q)], q["t"].to_numpy(), np.log(q["k"].to_numpy()), q["vol"].to_numpy(),
            np.r_[sptr, len(st)], np.log(st["k"].to_numpy()), ex, g0, ng, vol)
    own = np.full((len(st), ng), np.nan, np.float32)
    sr = pd.Series(np.arange(len(st)), index=pd.MultiIndex.from_frame(st))
    qr = sr.reindex(pd.MultiIndex.from_frame(q[["texp", "k"]])).to_numpy()
    qg = ((q["t"].to_numpy() - g0) // STEP + 1).astype(int)
    use = (qg < ng) & ~np.isnan(qr)
    own[qr[use].astype(int), qg[use]] = q["vol"].to_numpy()[use]
    c = np.r_[0.0, np.cumsum(idx)]
    settle, fwd = {}, {}
    for e, h in o.groupby("texp"):
        a, b = np.searchsorted(t, [e - STEP, e])
        settle[e] = (c[b] - c[a]) / (b - a) if b > a and e <= grid[-1] else np.nan
        m = np.searchsorted(h["t"].to_numpy(), grid, side="right") - 1
        fwd[e] = h["fwd"].to_numpy()[np.maximum(m, 0)]
    both = pd.concat([st.assign(call=True), st.assign(call=False)], ignore_index=True)
    both["settle"] = both["texp"].map(settle)
    src = np.tile(np.arange(len(st)), 2)
    V, D = np.full((len(both), ng), np.nan), np.zeros((len(both), ng))
    _value_grid(vol[src], own[src], both["k"].to_numpy(), both["call"].to_numpy(), both["texp"].to_numpy(),
                np.stack([fwd[e] for e in both["texp"]]), g0, S, both["settle"].to_numpy(), V, D)
    rows = pd.Series(np.arange(len(both)), index=pd.MultiIndex.from_frame(both[["texp", "k", "call"]]))
    o["row"] = rows.reindex(pd.MultiIndex.from_frame(o[["texp", "k", "call"]])).fillna(-1).to_numpy().astype(int)
    return grid, S, both, V, D
