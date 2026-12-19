"""Hourly SSVI reference fits: A's hourly recipe, rebuilt in B so prints can be left out.

A's recipe (``run_design._snapshot_worker`` + ``day_proxy``) at hour H, with ``FROZEN_CFG``:
the forward curve from ``forward.curve_inputs(H)`` (perp close, dated-future closes and put-call parity over option
prints in [H-1h, H]) with ``min_node_T = snapshot.MIN_NODE_T``; option prints in [H-1h, H]; perp closes in
[H-2h, H]; the spread proxy ``costs.spread_proxy`` over prints in [D-1d, D-1ms] with the curve at D = H 00:00
(None without a curve or a usable print); then ``snapshot.build(..., models=("ssvi",))``.

``build_hour`` calls A's ``parity_forward``, ``forward_curve``, ``spread_proxy``, ``load_perp`` and
``snapshot.build`` directly. Only the futures and per-expiry parity loop of ``forward.curve_inputs`` is
re-implemented (``_curve_inputs``), so the leave-out ids can be removed from the prints it reads.

A's fit reads the ``iv`` field (``snapshot.clean`` drops ``iv <= 0``; ``spread_proxy`` buckets by ``iv``) and
``mark_price`` (the proxy). That is the disclosed carve-out from the anti-goal pins: fair-value code never reads
``iv``; this module does, through A.
"""

import os
import pickle
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from volsurface import costs, forward, instruments, snapshot, store
from volsurface.ledger import year_frac
from volsurface.snapshot import SnapshotCfg
from volsurface.ssvi import SSVIParams

from optmm import lock

FROZEN_CFG = SnapshotCfg(1, 5.0, True)
HOUR = pd.Timedelta(hours=1)
DAY = pd.Timedelta(days=1)
MS = pd.Timedelta(milliseconds=1)


def _utc(x) -> pd.Timestamp:
    t = pd.Timestamp(x)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def _expiry_ts(e) -> pd.Timestamp:
    """An expiry as a UTC Timestamp, from a Timestamp or from ms since the epoch (``Orders.expiry``)."""
    if isinstance(e, (int, np.integer)):
        return pd.Timestamp(int(e), unit="ms", tz="UTC")
    return _utc(e)


@dataclass
class HourFit:
    """One hour's reference fit.

    ``params`` is A's SSVI fit (None when there is no curve or the fit failed); ``T`` maps each fitted expiry to its
    year fraction at ``at`` (A's ``Snapshot.T``); ``curve_inputs`` is ``(future_px, perp_px, parity)`` or None when
    the perp has no candle in the hour before ``at``; ``basis_index`` is the ``index_price`` of the last non-block
    print at or before ``at``, looking back one day (NaN if none).
    """

    at: pd.Timestamp
    params: SSVIParams | None
    T: dict
    curve_inputs: tuple | None
    basis_index: float
    _curve: Callable | None = field(default=None, init=False, repr=False, compare=False)
    _iv: dict | None = field(default=None, init=False, repr=False, compare=False)

    def __getstate__(self):
        d = dict(self.__dict__)
        d["_curve"] = None
        d.pop("_iv", None)
        return d


def curve(fit: HourFit) -> Callable:
    """``expiry -> (F_H(e), source)``: A's ``forward_curve`` at ``fit.at`` from the stored inputs, as the snapshot
    used it; ``(nan, "none")`` for every expiry without curve inputs. Built once per fit and memoised per expiry
    (the curve is a pure function of the expiry)."""
    if fit._curve is None:
        if fit.curve_inputs is None:
            fit._curve = lambda e: (float("nan"), "none")
        else:
            c = forward.forward_curve(fit.at, *fit.curve_inputs, min_node_T=snapshot.MIN_NODE_T)
            memo: dict = {}

            def at(e):
                k = int(e) if isinstance(e, (int, np.integer)) else _expiry_ts(e).value
                if k not in memo:
                    memo[k] = c(_expiry_ts(e))
                return memo[k]

            fit._curve = at
    return fit._curve


def ssvi_iv(fit: HourFit, expiry, K, beyond: str = "flat") -> np.ndarray:
    """Sticky-strike SSVI IV: k = ln(K / F_H(e)), T_H = year_frac(e, H), sigma = sqrt(w(k, T_H) / T_H).

    Inside the fitted range (up to the hour's last fitted expiry e_L) this is A's surface, unfitted expiries taking
    A's ``theta_at`` interpolation. Past e_L A holds theta flat, so sigma falls as 1/sqrt(T); instead:

    - ``beyond="flat"`` (marks, valuation, risk, markouts): flat-IV extrapolation, the last fitted smile at the same
      standardised moneyness, sigma = sigma_L(k * sqrt(T_L / T_H)) with sigma_L(k) = sqrt(w(k, T_L) / T_L) and T_L
      the fit's year fraction of e_L (design amendment A);
    - ``beyond="nan"`` (the ``ssvi`` fair at quote time): NaN, so the expiry is not quoted.

    NaN without params, at T_H <= 0 or where w < 0. Memoised on the fit per (expiry, strike array, beyond): the same
    inputs return the same (read-only) array, computed exactly as on the first call."""
    if beyond not in ("flat", "nan"):
        raise ValueError(f"beyond must be 'flat' or 'nan', got {beyond!r}")
    K = np.atleast_1d(np.asarray(K, dtype=float))
    key = (int(expiry) if isinstance(expiry, (int, np.integer)) else _expiry_ts(expiry).value, K.tobytes(), beyond)
    if fit._iv is None:
        fit._iv = {}
    out = fit._iv.get(key)
    if out is None:
        out = _ssvi_iv(fit, expiry, K, beyond)
        out.flags.writeable = False
        fit._iv[key] = out
    return out


def last_fitted(fit: HourFit):
    """``(e_L, T_L)``: the fit's last fitted expiry and its year fraction at ``fit.at`` (None, None if none)."""
    if not fit.T:
        return None, None
    e = max(fit.T, key=_expiry_ts)
    return _expiry_ts(e), float(fit.T[e])


def _ssvi_iv(fit: HourFit, expiry, K: np.ndarray, beyond: str) -> np.ndarray:
    e = _expiry_ts(expiry)
    T_H = year_frac(e, fit.at)
    if fit.params is None or not T_H > 0:
        return np.full(K.shape, np.nan)
    F = curve(fit)(e)[0]
    e_L, T_L = last_fitted(fit)
    T = T_H
    with np.errstate(divide="ignore", invalid="ignore"):
        k = np.log(K / F)
        if e_L is not None and e > e_L and T_L > 0:
            if beyond == "nan":
                return np.full(K.shape, np.nan)
            k, T = k * np.sqrt(T_L / T_H), T_L
        w = np.asarray(fit.params.w(k, T), dtype=float)
        return np.where(w >= 0, np.sqrt(np.maximum(w, 0.0) / T), np.nan)


def _drop(trades: pd.DataFrame, excl: frozenset) -> pd.DataFrame:
    if not excl or trades.empty:
        return trades
    return trades[~trades["trade_id"].astype(str).isin(excl)].reset_index(drop=True)


def _curve_inputs(at: pd.Timestamp, currency: str, trades: pd.DataFrame) -> tuple[dict, float, dict]:
    """``forward.curve_inputs(at, currency)`` with the option prints of [at - 1h, at] passed in (already without the
    left-out ids). Raises ValueError if the perp has no candle closed in the hour before ``at``."""
    start = at - HOUR
    perp = forward._last_close(store.load_candles(f"{currency}-PERPETUAL", start, at), at)
    if perp is None:
        raise ValueError(f"no {currency}-PERPETUAL candle before {at}")
    future_px: dict[pd.Timestamp, float] = {}
    names = sorted({n for d in {start.normalize(), at.normalize()} for n in store.candle_instruments(currency, d)})
    for name in names:
        expiry = instruments.parse(f"{name}-1-C").expiry if forward._FUT_RE.match(name) else None
        if expiry is None or expiry <= at:
            continue
        px = forward._last_close(store.load_candles(name, start, at), at)
        if px is not None:
            future_px[expiry] = px
    parity: dict[pd.Timestamp, float] = {}
    if not trades.empty:
        tr = trades[trades["block_trade_id"].isna() & trades["combo_id"].isna()] \
            if {"block_trade_id", "combo_id"} <= set(trades.columns) else trades
        tr = forward._parsed(tr)
        fut_days = {k.normalize() for k in future_px}
        for expiry in sorted(tr["expiry"].unique()):
            expiry = pd.Timestamp(expiry)
            if expiry > at and expiry.normalize() not in fut_days:
                f = forward.parity_forward(tr, expiry, at)
                if f is not None:
                    parity[expiry] = f
    return future_px, perp, parity


def _dump(f: Path, obj) -> None:
    """Pickle atomically (tmp file + rename)."""
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f"{f.name}.{os.getpid()}.tmp")
    tmp.write_bytes(pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL))
    tmp.replace(f)


def _day_proxy(currency: str, day: pd.Timestamp, excl: frozenset, cache: Path | None):
    """A's ``day_proxy``: ``spread_proxy`` over prints in [day - 1d, day - 1ms] with the curve at ``day`` 00:00;
    None without a curve or a usable print. Cached at ``{cache}/proxy/{day}.pkl`` only when nothing is left out."""
    f = cache / "proxy" / f"{day.date()}.pkl" if cache is not None and not excl else None
    if f is not None and f.exists():
        return pickle.loads(f.read_bytes())
    par = store.load_trades(currency, day - HOUR, day)
    pr = None
    if excl and cache is not None:
        pr = store.load_trades(currency, day - DAY, day - MS)
        if not any(t["trade_id"].astype(str).isin(excl).any() for t in (par, pr) if not t.empty):
            return _day_proxy(currency, day, frozenset(), cache)  # nothing left out lies in the proxy's inputs
    try:
        inp = _curve_inputs(day, currency, _drop(par, excl))
        c = forward.forward_curve(day, *inp, min_node_T=snapshot.MIN_NODE_T)
    except ValueError:
        c = None
    p = None
    if c is not None:
        tr = _drop(store.load_trades(currency, day - DAY, day - MS) if pr is None else pr, excl)
        if len(tr):
            t = costs.spread_proxy(forward._parsed(tr), c)
            p = None if t.empty else t
    if f is not None:
        _dump(f, p)
    return p


def _basis_index(trades: pd.DataFrame) -> float:
    if trades.empty:
        return float("nan")
    t = trades[trades["block_trade_id"].isna()] if "block_trade_id" in trades.columns else trades
    if t.empty:
        return float("nan")
    return float(t["index_price"].to_numpy(float)[np.argsort(t["timestamp"].to_numpy(), kind="stable")[-1]])


def _build(currency: str, H, exclude_ids, cache: Path | None) -> HourFit:
    H = _utc(H)
    lock.check(H - DAY, H)
    excl = frozenset(str(i) for i in exclude_ids)
    trades = _drop(store.load_trades(currency, H - HOUR * FROZEN_CFG.window_h, H), excl)
    basis = _basis_index(trades)
    if not np.isfinite(basis):  # no print in the hour: the last non-block print <= H, looking back a day
        basis = _basis_index(_drop(store.load_trades(currency, H - DAY, H - HOUR * FROZEN_CFG.window_h - MS), excl))
    try:
        inp = _curve_inputs(H, currency, trades)
    except ValueError:
        return HourFit(H, None, {}, None, basis)
    perp = snapshot.load_perp(currency, H - HOUR * (FROZEN_CFG.window_h + 1), H)
    snap = snapshot.build(H, trades, forward.forward_curve(H, *inp, min_node_T=snapshot.MIN_NODE_T), FROZEN_CFG,
                          _day_proxy(currency, H.normalize(), excl, cache), models=("ssvi",), perp=perp)
    return HourFit(H, snap.fits.get("ssvi"), dict(snap.T), inp, basis)


def build_hour(currency: str, H, exclude_ids=frozenset(), cache=None) -> HourFit:
    """A's hourly fit at H, with the prints whose API ``trade_id`` is in ``exclude_ids`` removed from the window, the
    parity (at H and at D = H 00:00) and the day proxy. B's lock is checked on [H - 1 day, H] first.

    With ``cache`` the unexcluded day proxy is read from / written to ``{cache}/proxy/`` and reused whenever no
    excluded id lies in the proxy's inputs (the usual case: an order of the day D itself)."""
    return _build(currency, H, exclude_ids, None if cache is None else Path(cache))


def hour_fit(currency: str, H, cache) -> HourFit:
    """``build_hour`` without exclusions, cached at ``{cache}/fits/{H:%Y%m%dT%H}.pkl`` (and the day proxy at
    ``{cache}/proxy/``). Lock-checked before any read."""
    H = _utc(H)
    lock.check(H - DAY, H)
    f = Path(cache) / "fits" / f"{H:%Y%m%dT%H}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    fit = _build(currency, H, frozenset(), Path(cache))
    _dump(f, fit)
    return fit
