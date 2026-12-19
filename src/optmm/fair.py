"""Fair IV at quote time from two sources, using only data time-stamped at or before t_q = t - L.

- ``ssvi``: the strict H_q = floor_hour(t_q) fit, read sticky-strike (``fits.ssvi_iv``). No fit with params at H_q
  pauses ssvi quoting for that hour (``src_fair`` "none"), and so does an expiry past the fit's last fitted expiry
  (design amendment A: A's flat-theta extrapolation there is not a fair value).
- ``mark``: the IV inverted from the ``mark_price`` of the instrument's last print at or before t_q, at most 60 min
  old, inverted on the OTM leg at B's own forward at that print's time (``market.forwards``), held sticky-strike.
  A missing, old or non-invertible mark falls back to ``ssvi`` (``mark_fallback``).

Never reads the trade ``iv`` field.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from volsurface import instruments, snapshot

from optmm import config, fits, flow, market

MARK_MAX_AGE_MS = 3_600_000
YEAR_MS = config.YEAR_DAYS * 86_400_000
K_SCOPE = 0.35


@dataclass
class MarkBook:
    """Per instrument (aligned to ``names``): sorted print times ``t_ms`` and the mark IV ``sigma`` (NaN where the
    mark does not invert or the forward is stale)."""

    names: tuple
    t_ms: list
    sigma: list

    def index(self) -> dict[str, int]:
        return {n: i for i, n in enumerate(self.names)}


def mark_book(trades: pd.DataFrame, dm: market.DayMarket, names=None) -> MarkBook:
    """Mark IVs of every non-block print in ``trades`` (combo legs included; the runner feeds prints from day - 2h).

    ``names`` fixes the instrument order (pass ``orders.names`` to align with ``Orders.inst``); by default the
    sorted instruments of ``trades``. Instruments without prints get empty arrays."""
    df = flow._non_block(trades)
    if names is None:
        names = tuple(sorted(df["instrument_name"].unique()))
    names = tuple(names)
    pos = {n: i for i, n in enumerate(names)}
    df = df[df["instrument_name"].isin(pos)]
    t_out = [np.zeros(0, np.int64) for _ in names]
    s_out = [np.zeros(0) for _ in names]
    if df.empty:
        return MarkBook(names, t_out, s_out)
    parsed = {n: instruments.parse(n) for n in df["instrument_name"].unique()}
    t = df["timestamp"].to_numpy(np.int64)
    nm = df["instrument_name"].to_numpy()
    e = np.array([int(parsed[n].expiry.value // 1_000_000) for n in nm], dtype=np.int64)
    K = np.array([parsed[n].strike for n in nm], dtype=float)
    kind = np.array([parsed[n].kind for n in nm])
    mark = df["mark_price"].to_numpy(float)
    F, _ = market.forwards(dm, t, e)
    T = (e - t) / YEAR_MS
    sig = np.full(len(t), np.nan)
    ok = np.isfinite(F) & (F > 0) & (T > 0) & np.isfinite(mark)
    if ok.any():
        sig[ok] = snapshot._otm_iv(mark[ok], F[ok], K[ok], T[ok], kind[ok])[0]
    code = np.array([pos[n] for n in nm])
    o = np.lexsort((t, code))
    code, t, sig = code[o], t[o], sig[o]
    bounds = np.searchsorted(code, np.arange(len(names) + 1))
    for i in range(len(names)):
        t_out[i], s_out[i] = t[bounds[i]:bounds[i + 1]], sig[bounds[i]:bounds[i + 1]]
    return MarkBook(names, t_out, s_out)


@dataclass
class QuoteInputs:
    """Per order: ``t_q`` = t - L; quote forward ``F`` and its source ``src_und`` (index / perp / stale); ``T`` at the
    order time; ``k`` = ln(K/F); fair ``sigma`` and ``src_fair`` (ssvi / mark / mark_fallback / none); ``bucket``
    (``config.bucket``); ``fitted`` (expiry fitted in the H_q snapshot); ``in_scope`` (T >= 2 d, T <= 120 d,
    |k| <= 0.35 and listed)."""

    t_q: np.ndarray
    F: np.ndarray
    T: np.ndarray
    k: np.ndarray
    sigma: np.ndarray
    bucket: np.ndarray
    fitted: np.ndarray
    in_scope: np.ndarray
    src_fair: np.ndarray
    src_und: np.ndarray


def _ssvi(orders, dm, t_q, e, K, beyond: str = "nan") -> tuple[np.ndarray, np.ndarray]:
    """SSVI sigma at the strict H_q fit and the fitted flag. ``beyond="nan"`` (the fair): no sigma past the fit's last
    fitted expiry; ``"flat"`` (greeks): the flat-IV extrapolation of ``fits.ssvi_iv``."""
    sig = np.full(len(t_q), np.nan)
    fitted = np.zeros(len(t_q), bool)
    H = t_q // market.HOUR_MS * market.HOUR_MS
    for h in np.unique(H):
        fit = market.fit_for(dm, int(h), strict=True)
        if fit is None:
            continue
        m = H == h
        fitted[m] = np.isin(e[m], [int(x.value // 1_000_000) for x in fit.T])
        for ex in np.unique(e[m]):
            mm = m & (e == ex)
            sig[mm] = fits.ssvi_iv(fit, int(ex), K[mm], beyond=beyond)
    return sig, fitted


def _marks(orders, mb: MarkBook, t_q) -> np.ndarray:
    out = np.full(len(t_q), np.nan)
    pos = mb.index()
    for i, name in enumerate(orders.names):
        j = pos.get(name)
        m = orders.inst == i
        if j is None or not m.any() or not len(mb.t_ms[j]):
            continue
        p = market._last(mb.t_ms[j], t_q[m])
        ok = (p >= 0) & (t_q[m] - mb.t_ms[j][np.clip(p, 0, None)] <= MARK_MAX_AGE_MS)
        out[m] = np.where(ok, mb.sigma[j][np.clip(p, 0, None)], np.nan)
    return out


def quote_inputs(orders, dm: market.DayMarket, mb: MarkBook, source: str, L_ms: int, listed) -> QuoteInputs:
    """Fair-value inputs for every order, from data at or before t - L only."""
    if source not in ("ssvi", "mark"):
        raise ValueError(f"unknown fair source {source!r}")
    t_q = np.asarray(orders.t_ms, dtype=np.int64) - int(L_ms)
    e = orders.expiry[orders.inst]
    K = orders.strike[orders.inst]
    F, src_und = market.forwards(dm, t_q, e)
    T = (e - np.asarray(orders.t_ms, dtype=np.int64)) / YEAR_MS
    with np.errstate(divide="ignore", invalid="ignore"):
        k = np.log(K / F)
    s_ssvi, fitted = _ssvi(orders, dm, t_q, e, K)
    if source == "ssvi":
        sigma = s_ssvi
        src_fair = np.where(np.isfinite(sigma), "ssvi", "none")
    else:
        s_mark = _marks(orders, mb, t_q)
        use = np.isfinite(s_mark)
        sigma = np.where(use, s_mark, s_ssvi)
        src_fair = np.where(use, "mark", np.where(np.isfinite(s_ssvi), "mark_fallback", "none"))
    bucket = np.array([config.bucket(x) for x in T], dtype=np.int64)
    short = np.array([config.T_lt_2d(x) for x in T], dtype=bool)
    in_scope = ~short & (bucket >= 0) & (np.abs(k) <= K_SCOPE) & np.asarray(listed, dtype=bool)
    return QuoteInputs(t_q=t_q, F=F, T=T, k=k, sigma=sigma, bucket=bucket, fitted=fitted, in_scope=in_scope,
                       src_fair=src_fair, src_und=src_und)
