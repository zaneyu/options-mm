"""Holdout inference: HAC and weekly bounds, method-matched MDE, the coverage and size checks, and the Q1-Q3 rules.

- Primary: one-sided 95% Newey-West (Bartlett, 5 lags) bound on the mean of a daily series, using A's
  ``stats._lrv`` / ``stats.hac_t``. MDE = (z_.95 + z_.8) sqrt(LRV_design / n_holdout).
- Fallback (coverage of the HAC bound below 0.90): non-overlapping 7-day means from the split's first day (a short
  tail is folded into the last week, NaN days are left out of their week), Student t; MDE = (t_.95 + t_.8) sd_week / sqrt(m),
  m = n_holdout // 7 (52).
- Coverage: stationary bootstrap (mean block 5) of the centred design series at holdout length; the share of HAC
  bounds at or below 0. Size: iid resamples of the centred design values; the false-positive rate of the nominal
  bound and the size-corrected critical value (A's ``prereg_power`` recipe, at the HAC or weekly statistic).
- Q1 "edge exists" / "no evidence" / "underpowered" / "undetermined" (delta = 0). Q2 a two-sided paired HAC CI.
  Q3 "skew helps" if the joint stationary-bootstrap 95% upper bound of SD(kappa_alt)/SD(kappa=0) is below 1 and the
  one-sided lower bound of mean(kappa_alt - kappa0) is above -delta; else "no evidence" if the difference's MDE is at
  most delta, "underpowered" if not.

Every function drops NaN observations first (the weekly ones keep the calendar and drop NaN inside each week).
"""

import math

import numpy as np
from scipy import stats as sps
from volsurface import stats

LAGS = 5
ALPHA = 0.05
POWER = 0.80
N_HOLDOUT = 365  # 2025-12-01 .. 2026-11-30
WEEK = 7
METHODS = ("hac", "weekly")
COVERAGE_MIN = 0.90
COVERAGE_BLOCK = 5
COVERAGE_SIMS = 2000
Q3_BLOCK = 5
Q3_BOOT = 10000
DELTA_FRAC = 0.10
# Secondary Q1 estimates: signed sums of daily attribution columns (fees and hedge costs are positive costs).
SECONDARY = {
    "sec_spread": {"label": "spread capture before inventory", "terms": {"edge_ref": 1, "fee_option": -1}},
    "sec_carry": {"label": "plus short-gamma carry, which includes the variance premium",
                  "terms": {"edge_ref": 1, "fee_option": -1, "fee_hedge": -1, "slip_hedge": -1, "basis": 1,
                            "theta": 1, "gamma": 1}},
}


def _clean(x) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    return a[np.isfinite(a)]


def _check_method(method: str) -> None:
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")


# ---------------------------------------------------------------- HAC

def hac_se(x, lags: int = LAGS) -> float:
    """Newey-West standard error of the mean (``stats._lrv``); NaN with fewer than 2 observations."""
    a = _clean(x)
    if len(a) < 2:
        return math.nan
    return float(np.sqrt(stats._lrv(a, lags) / len(a)))


def hac_lower(x, lags: int = LAGS, alpha: float = ALPHA, crit: float | None = None) -> float:
    """One-sided lower bound mean - crit * HAC se; ``crit`` defaults to z_{1-alpha} (a size-corrected value
    replaces it for the secondary bound)."""
    a = _clean(x)
    c = sps.norm.ppf(1 - alpha) if crit is None else crit
    return float(a.mean() - c * hac_se(a, lags)) if len(a) >= 2 else math.nan


def hac_ci(x, lags: int = LAGS, level: float = 0.95) -> tuple[float, float]:
    """Two-sided HAC confidence interval for the mean."""
    a = _clean(x)
    if len(a) < 2:
        return (math.nan, math.nan)
    h = sps.norm.ppf(0.5 + level / 2) * hac_se(a, lags)
    m = float(a.mean())
    return (m - h, m + h)


# ---------------------------------------------------------------- weekly fallback

def weekly(x) -> np.ndarray:
    """Non-overlapping 7-day means of a calendar-aligned daily series (index 0 = the split's first day). A tail
    shorter than a week is folded into the last week (365 = 52 x 7 + 1: the last week has 8 days, so the terminal day,
    and the liquidation row added to it, stay in the bound); no full week gives none. NaN days are left out of their
    week, and an all-NaN week is dropped."""
    a = np.asarray(x, dtype=float)
    k = len(a) // WEEK
    if k == 0:
        return np.zeros(0)
    g = np.minimum(np.arange(len(a)) // WEEK, k - 1)
    ok = np.isfinite(a)
    n = np.bincount(g, weights=ok.astype(float), minlength=k)
    s = np.bincount(g, weights=np.where(ok, a, 0.0), minlength=k)
    return s[n > 0] / n[n > 0]


def _t_lower(w: np.ndarray, alpha: float, crit: float | None = None) -> float:
    m = len(w)
    if m < 2:
        return math.nan
    c = sps.t.ppf(1 - alpha, m - 1) if crit is None else crit
    return float(w.mean() - c * w.std(ddof=1) / np.sqrt(m))


def weekly_lower(x, alpha: float = ALPHA, crit: float | None = None) -> float:
    """One-sided Student-t lower bound on the mean of ``weekly(x)``; NaN with fewer than 2 weeks. ``crit`` defaults
    to t_{1-alpha, m-1} (a size-corrected value replaces it for the secondary bound)."""
    return _t_lower(weekly(x), alpha, crit)


# ---------------------------------------------------------------- MDE

def mde(x_design, n_holdout: int, method: str, lags: int = LAGS, alpha: float = ALPHA, power: float = POWER) -> float:
    """Method-matched MDE at the holdout length from the design series:

    - ``hac``: (z_{1-alpha} + z_power) * sqrt(_lrv(x, lags) / n_holdout);
    - ``weekly``: (t_{1-alpha, m-1} + t_{power, m-1}) * sd(weekly(x)) / sqrt(m), m = n_holdout // 7.

    NaN when the design series is too short (fewer than 2 values or weeks)."""
    _check_method(method)
    if method == "hac":
        a = _clean(x_design)
        if len(a) < 2:
            return math.nan
        return float((sps.norm.ppf(1 - alpha) + sps.norm.ppf(power)) * np.sqrt(stats._lrv(a, lags) / n_holdout))
    w = weekly(x_design)
    m = n_holdout // WEEK
    if len(w) < 2 or m < 2:
        return math.nan
    return float((sps.t.ppf(1 - alpha, m - 1) + sps.t.ppf(power, m - 1)) * w.std(ddof=1) / np.sqrt(m))


# ---------------------------------------------------------------- bootstrap, coverage, size

def stationary_indices(n: int, mean_block: float, n_boot: int, rng: np.random.Generator,
                       m: int | None = None) -> np.ndarray:
    """(n_boot, m) indices into range(n) of Politis-Romano stationary-bootstrap resamples (circular, geometric blocks
    of mean ``mean_block``); ``m`` defaults to n. Shared indices resample several series on the same days."""
    m = n if m is None else m
    new_block = rng.random((n_boot, m)) < 1.0 / mean_block
    new_block[:, 0] = True
    starts = rng.integers(0, n, size=(n_boot, m))
    pos = np.arange(m)
    last = np.maximum.accumulate(np.where(new_block, pos, 0), axis=1)
    base = np.take_along_axis(starts, last, axis=1)
    return (base + (pos - last)) % n


def coverage(x, n_holdout: int = N_HOLDOUT, mean_block: float = COVERAGE_BLOCK, n_sims: int = COVERAGE_SIMS,
             seed: int = 0, lags: int = LAGS, alpha: float = ALPHA) -> float:
    """Share of stationary-bootstrap resamples of the centred design series, at holdout length, whose one-sided HAC
    lower bound is at or below the true mean 0."""
    a = _clean(x)
    if len(a) < 2:
        return math.nan
    c = a - a.mean()
    idx = stationary_indices(len(c), mean_block, n_sims, np.random.default_rng(seed), m=n_holdout)
    lows = np.array([hac_lower(c[i], lags, alpha) for i in idx])
    return float(np.mean(lows <= 0))


def size_check(x, n_holdout: int = N_HOLDOUT, n_sims: int = COVERAGE_SIMS, seed: int = 0, method: str = "hac",
               lags: int = LAGS, alpha: float = ALPHA) -> dict:
    """Size under skew: n_sims iid resamples of n_holdout centred design values. ``fpr`` is the share whose
    statistic (HAC t, or the weekly-means t) exceeds the nominal critical value ``crit_nominal`` (z or t_{m-1});
    ``crit`` is the statistic's (1 - alpha) quantile, the size-corrected critical value."""
    _check_method(method)
    a = _clean(x)
    m = n_holdout // WEEK
    nominal = float(sps.norm.ppf(1 - alpha) if method == "hac" else sps.t.ppf(1 - alpha, m - 1))
    out = {"method": method, "n_holdout": n_holdout, "n_sims": n_sims, "seed": seed, "crit_nominal": nominal}
    if len(a) < 2:
        return {**out, "fpr": math.nan, "crit": math.nan}
    s = np.random.default_rng(seed).choice(a - a.mean(), size=(n_sims, n_holdout), replace=True)
    with np.errstate(all="ignore"):
        if method == "hac":
            t = np.array([stats.hac_t(r, lags) for r in s])
        else:
            w = s[:, :m * WEEK].reshape(n_sims, m, WEEK).mean(axis=2)
            t = w.mean(axis=1) / (w.std(axis=1, ddof=1) / np.sqrt(m))
    t = t[np.isfinite(t)]
    if not t.size:
        return {**out, "fpr": math.nan, "crit": math.nan}
    return {**out, "fpr": float(np.mean(t > nominal)), "crit": float(np.quantile(t, 1 - alpha))}


def lower(x, method: str, alpha: float = ALPHA, lags: int = LAGS) -> float:
    """The pre-registered one-sided lower bound: ``hac_lower`` or ``weekly_lower``."""
    _check_method(method)
    return hac_lower(x, lags, alpha) if method == "hac" else weekly_lower(x, alpha)


# ---------------------------------------------------------------- decision rules

def decide_q1(lower: float, mde: float, delta: float) -> str:
    """"undetermined" if delta is 0; else "edge exists" if lower > 0; else "no evidence" if mde <= delta; else
    "underpowered". ValueError on a non-finite input."""
    if not (np.isfinite(lower) and np.isfinite(mde) and np.isfinite(delta)):
        raise ValueError(f"decide_q1 needs finite inputs, got lower={lower}, mde={mde}, delta={delta}")
    if delta == 0:
        return "undetermined"
    if lower > 0:
        return "edge exists"
    return "no evidence" if mde <= delta else "underpowered"


def q2(diff, lags: int = LAGS, level: float = 0.95) -> dict:
    """Two-sided paired HAC test of the daily P&L difference: mean, CI, HAC t, n; ``claim`` only if the CI
    excludes 0."""
    a = _clean(diff)
    lo, hi = hac_ci(a, lags, level)
    with np.errstate(all="ignore"):
        t = float(stats.hac_t(a, lags)) if len(a) >= 2 else math.nan
    return {"mean": float(a.mean()) if len(a) else math.nan, "lo": lo, "hi": hi, "t": t, "n": len(a),
            "level": level, "claim": bool(lo > 0 or hi < 0)}


def q3(x_alt, x0, delta: float, mde: float, method: str, n_boot: int = Q3_BOOT, seed: int = 0,
       mean_block: float = Q3_BLOCK, lags: int = LAGS, alpha: float = ALPHA) -> dict:
    """Q3 on calendar-aligned daily P&L of kappa_alt and kappa = 0. ``sd_ratio_hi`` is the 95% quantile of
    SD(kappa_alt)/SD(kappa=0) over a stationary bootstrap that resamples the days both series have jointly;
    ``lower`` the one-sided lower bound (``method``) of the daily difference; ``mde`` the pre-registered design MDE of
    that difference (power.csv)."""
    _check_method(method)
    xa, xb = np.asarray(x_alt, dtype=float), np.asarray(x0, dtype=float)
    if xa.shape != xb.shape:
        raise ValueError("q3 needs two calendar-aligned series of the same length")
    diff = xa - xb
    both = np.isfinite(diff)
    pa, pb = xa[both], xb[both]
    hi = sd_ratio = math.nan
    if len(pa) >= 2:
        idx = stationary_indices(len(pa), mean_block, n_boot, np.random.default_rng(seed))
        with np.errstate(all="ignore"):
            r = pa[idx].std(axis=1, ddof=1) / pb[idx].std(axis=1, ddof=1)
            sd_ratio = float(pa.std(ddof=1) / pb.std(ddof=1))
        r = r[np.isfinite(r)]
        hi = float(np.quantile(r, 0.95)) if r.size else math.nan
    lo = lower(diff, method, alpha, lags)
    if hi < 1 and lo > -delta:
        verdict = "skew helps"
    else:
        verdict = "no evidence" if mde <= delta else "underpowered"
    return {"verdict": verdict, "sd_ratio": sd_ratio, "sd_ratio_hi": hi, "lower": lo,
            "mean_diff": float(diff[both].mean()) if both.any() else math.nan, "delta": delta, "mde": mde,
            "method": method, "n": int(both.sum())}
