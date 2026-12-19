"""Design-period sizing, the configuration grid and the selection rule.

- Sizing flow: every in-scope non-combo taker order, at the ``ssvi`` reference and the order's own time, with data
  strictly before t (``STRICT_MS``): an order never feeds its own forward, fit or listing.
- ``V_ref[b] = 5 * median_day |net signed taker vega in b| * min(Q, m) / m`` with m the median taker size (design
  amendment B: a fill never exceeds the taker's order, so Q > m cannot scale capture up); ``G_ref`` likewise from
  the daily net Gamma$ over all buckets. Vega in USD per vol point, Gamma$ = qty * Gamma * F * S * 0.01
  (``quote.unit_greeks``).
- Pick: the highest full-design HAC t (Newey-West, 5 lags) of mean daily P&L among configurations with at least 95%
  of the grid's maximum fill-days; ties go to smaller h, then kappa, then b, then ssvi.
"""

import math
import re
from dataclasses import replace

import numpy as np
import pandas as pd
from volsurface import stats

from optmm import config, fair, flow, market, quote, sim

STRICT_MS = 1  # L = 0 on integer-ms data: everything at or before t - 1 ms is everything strictly before t
HAC_LAGS = 5
FILL_DAYS_MIN = 95  # percent of the grid's maximum fill-days
LIMIT_MULT = 5.0
FLOW_COLS = ("day", "t_ms", "oid", "instrument_name", "bucket", "vega", "gamma", "size")
_KEY = re.compile(r"^(?P<cur>[A-Z]+)_(?P<fair>ssvi|mark)_h(?P<h>[^_]+)_k(?P<k>[^_]+)_b(?P<b>[^_]+)_L(?P<L>[^_]+)"
                  r"_q(?P<q>[^_]+)_(?P<cr>ct|cw)_c(?P<c>[01])$")


# ---------------------------------------------------------------- sizing

def flow_greeks(orders: flow.Orders, qi: fair.QuoteInputs, dm: market.DayMarket) -> pd.DataFrame:
    """One row per in-scope order with a fair IV, a forward and a spot: ``day``, ``bucket``, signed ``vega`` (USD
    per vol point) and ``gamma`` (Gamma$) of the taker's side (+ = taker buys) for the order's ``size``, all at
    ``qi`` (its F, T and sigma) and S at ``qi.t_q``."""
    m = np.asarray(qi.in_scope, bool) & np.isfinite(qi.sigma) & np.isfinite(qi.F)
    rows = []
    for j in np.flatnonzero(m):
        S = market.spot_at(dm, int(qi.t_q[j]))
        if not math.isfinite(S):
            continue
        i = int(orders.inst[j])
        v1, g1 = quote.unit_greeks(float(qi.F[j]), float(orders.strike[i]), float(qi.T[j]), float(qi.sigma[j]),
                                   str(orders.kind[i]), S)
        sq = float(orders.side[j]) * float(orders.total[j])
        t = int(orders.t_ms[j])
        rows.append((pd.Timestamp(t, unit="ms", tz="UTC").normalize(), t, int(orders.oid[j]), orders.names[i],
                     int(qi.bucket[j]), sq * v1, sq * g1, float(orders.total[j])))
    df = pd.DataFrame(rows, columns=list(FLOW_COLS))
    return df.astype({"t_ms": np.int64, "oid": np.int64, "bucket": np.int64, "vega": float, "gamma": float,
                      "size": float})


def day_flow(inp: sim.DayInputs) -> pd.DataFrame:
    """The sizing flow of one day: non-combo orders (the primary run's flow), listed and priced from data strictly
    before each order's t (``fair.quote_inputs`` with ssvi at L = 0, applied as ``STRICT_MS``)."""
    o = sim._subset(inp.orders, ~inp.orders.combo)
    listed = flow.listed(o, inp.print_t, inp.prior_last, STRICT_MS)
    qi = fair.quote_inputs(o, inp.dm, inp.mb, "ssvi", STRICT_MS, listed)
    return flow_greeks(o, qi, inp.dm)


def sizing(flow_df: pd.DataFrame, Q: float) -> dict:
    """``V_ref`` (per bucket) and ``G_ref`` = 5 x median x min(Q, med_size) / med_size, the medians they come from (``med_vega`` per bucket, ``med_gamma``,
    ``med_size``), ``Q``, ``pos_lim`` = 10 Q and ``n_days``. Days are those present in ``flow_df``; a bucket
    without flow on a day nets 0 there."""
    days = sorted(flow_df["day"].unique())
    net_v = flow_df.groupby(["day", "bucket"])["vega"].sum().unstack("bucket")
    net_v = net_v.reindex(index=days, columns=[0, 1, 2]).fillna(0.0)
    net_g = flow_df.groupby("day")["gamma"].sum().reindex(days).fillna(0.0)
    med_v = [float(np.median(np.abs(net_v[b].to_numpy()))) for b in (0, 1, 2)]
    med_g = float(np.median(np.abs(net_g.to_numpy())))
    med_s = float(flow_df["size"].median())
    f = min(Q, med_s) / med_s  # a fill never exceeds the taker's order: Q above the median size scales nothing up
    return {"V_ref": tuple(LIMIT_MULT * v * f for v in med_v), "G_ref": LIMIT_MULT * med_g * f,
            "med_vega": tuple(med_v), "med_gamma": med_g, "med_size": med_s, "Q": float(Q), "pos_lim": 10.0 * Q,
            "n_days": len(days), "n_orders": len(flow_df)}


# ---------------------------------------------------------------- grid and keys

def grid_cfgs(currency: str) -> list[sim.SimCfg]:
    """The 54 grid configurations (fair x h x kappa x b) at the primary L, q, crossed sides trade, combos out."""
    g, p = config.grid()["grid"], config.grid()["primary"]
    return [sim.SimCfg(f, float(h), float(k), float(b), L_s=float(p["L_s"]), q=float(p["q"]),
                       currency=currency.upper())
            for f in g["fair"] for h in g["h_vol_points"] for k in g["kappa_vol_points"] for b in g["b"]]


def parse_key(key: str) -> sim.SimCfg:
    """The ``SimCfg`` whose ``key`` is ``key`` (ValueError if it is not one)."""
    m = _KEY.match(key)
    if m is None:
        raise ValueError(f"not a SimCfg key: {key!r}")
    c = sim.SimCfg(m["fair"], float(m["h"]), float(m["k"]), float(m["b"]), L_s=float(m["L"]), q=float(m["q"]),
                   crossed="trade" if m["cr"] == "ct" else "withdraw", combos=m["c"] == "1", currency=m["cur"])
    if c.key != key:
        raise ValueError(f"not a canonical SimCfg key: {key!r}")
    return c


def _tie(key: str) -> tuple:
    """Tie order: smaller h, then kappa, then b, then ssvi before mark (unparseable keys last, by name)."""
    try:
        c = parse_key(key)
    except ValueError:
        return (math.inf, math.inf, math.inf, 2, key)
    return (c.h, c.kappa, c.band, 0 if c.fair == "ssvi" else 1, key)


# ---------------------------------------------------------------- selection

def _hac(x: np.ndarray) -> float:
    if len(x) < 2:
        return math.nan
    with np.errstate(all="ignore"):
        return float(stats.hac_t(x, lags=HAC_LAGS))


def summarize(daily: dict) -> pd.DataFrame:
    """Per key: ``mean``, ``sd`` and ``hac_t`` (5 lags) of daily ``pnl``, ``n_days``, ``fill_days`` (days with a
    fill) and ``sum``."""
    rows = []
    for key, df in daily.items():
        x = df["pnl"].to_numpy(float)
        rows.append({"key": key, "mean": float(x.mean()) if len(x) else math.nan,
                     "sd": float(x.std(ddof=1)) if len(x) > 1 else math.nan, "hac_t": _hac(x), "n_days": len(x),
                     "fill_days": int((df["n_fills"].to_numpy() > 0).sum()), "sum": float(x.sum())})
    return pd.DataFrame(rows, columns=["key", "mean", "sd", "hac_t", "n_days", "fill_days", "sum"])


def eligible(summary: pd.DataFrame) -> pd.Series:
    """True where the configuration has at least 95% of the grid's maximum fill-days."""
    if "fill_days" not in summary.columns:
        return pd.Series(True, index=summary.index)
    fd = summary["fill_days"].astype(float)
    return fd * 100 >= FILL_DAYS_MIN * fd.max()


def _best(summary: pd.DataFrame) -> str:
    t = summary["hac_t"].astype(float) if "hac_t" in summary.columns else pd.Series(np.nan, index=summary.index)
    score = [(-v if math.isfinite(v) else math.inf, *_tie(k)) for k, v in zip(summary["key"], t, strict=True)]
    return summary["key"].iloc[int(min(range(len(score)), key=score.__getitem__))]


def pick(summary: pd.DataFrame) -> str:
    """The highest ``hac_t`` among eligible configurations (``eligible``); ties by ``_tie``."""
    s = summary[eligible(summary)]
    if s.empty:
        raise ValueError("no configuration to pick")
    return _best(s)


def _month(df: pd.DataFrame) -> pd.Series:
    return pd.to_datetime(df["day"], utc=True).dt.strftime("%Y-%m")


def rolling(daily: dict) -> pd.DataFrame:
    """Rolling origin, expanding window: for every calendar month from the second, ``pick`` on the months before it
    and the picked configuration's daily P&L in that month (``oos_*``). One row per origin month."""
    months = sorted(set().union(*(set(_month(df)) for df in daily.values())))
    tagged = {k: df.assign(_m=_month(df)) for k, df in daily.items()}
    rows = []
    for i, m in enumerate(months[1:], start=1):
        chosen = pick(summarize({k: df[df["_m"] < m] for k, df in tagged.items()}))
        x = tagged[chosen]
        x = x[x["_m"] == m]
        p = x["pnl"].to_numpy(float)
        rows.append({"origin": m, "train_months": i, "train_start": months[0], "chosen": chosen,
                     "oos_n_days": len(p), "oos_mean": float(p.mean()) if len(p) else math.nan,
                     "oos_sum": float(p.sum()), "oos_fill_days": int((x["n_fills"].to_numpy() > 0).sum())})
    return pd.DataFrame(rows, columns=["origin", "train_months", "train_start", "chosen", "oos_n_days", "oos_mean",
                                       "oos_sum", "oos_fill_days"])


def rolling_pooled(daily: dict, roll: pd.DataFrame) -> dict:
    """The design out-of-sample estimate: every origin month's daily P&L of its pick, pooled, with its mean, sd and
    HAC t (5 lags)."""
    parts = []
    for r in roll.itertuples(index=False):
        df = daily[r.chosen]
        parts.append(df.loc[_month(df) == r.origin, "pnl"].to_numpy(float))
    x = np.concatenate(parts) if parts else np.zeros(0)
    return {"n_days": len(x), "mean": float(x.mean()) if len(x) else math.nan,
            "sd": float(x.std(ddof=1)) if len(x) > 1 else math.nan, "hac_t": _hac(x),
            "n_origins": len(roll), "n_distinct_picks": int(roll["chosen"].nunique()) if len(roll) else 0}


def frozen(summary: pd.DataFrame, chosen: str) -> dict:
    """The holdout set: ``chosen``; ``other_source``, the best configuration of the other fair source (fill-day
    rule relative to the whole grid; if it leaves none of that source, relative to the source's own maximum, and
    ``other_source_rule`` says so); ``kappa0`` and ``kappa_alt`` (the chosen configuration at kappa 0 and at the
    chosen kappa if > 0, else 1)."""
    c = parse_key(chosen)
    keys = set(summary["key"])
    other = "mark" if c.fair == "ssvi" else "ssvi"

    def fair_of(k):
        try:
            return parse_key(k).fair
        except ValueError:
            return None

    same = summary["key"].map(fair_of) == other
    cand = summary[same & eligible(summary)]
    rule = "grid"
    if cand.empty:
        cand, rule = summary[same], "source"
    if cand.empty:
        raise ValueError(f"no {other} configuration in the summary")
    out = {"chosen": chosen, "other_source": pick(cand) if rule == "source" else _best(cand),
           "kappa0": replace(c, kappa=0.0).key, "kappa_alt": replace(c, kappa=c.kappa if c.kappa > 0 else 1.0).key,
           "other_source_rule": rule}
    missing = [out[r] for r in ("kappa0", "kappa_alt") if out[r] not in keys]
    if missing:
        raise ValueError(f"frozen configurations not in the grid: {missing}")
    return out


# ---------------------------------------------------------------- workers for scripts/run_design.py
# (module-level, so spawn processes can import them)

def flow_day_worker(a) -> pd.DataFrame:
    """``day_flow`` of one cached day: ``a = (currency, day, cache, terminal)``."""
    from optmm import runner

    currency, day, cache, terminal = a
    return day_flow(runner.day_inputs(currency, day, cache, terminal))


def bench_worker(a) -> dict:
    """One configuration over ``days`` from flat, timed: ``a = (cfg, qcfg, days, cache, out)``."""
    import time

    from optmm import runner

    cfg, qcfg, days, cache, out = a
    t0 = time.perf_counter()
    d = runner.run_config(cfg, qcfg, days, cache, out, None)
    return {"key": cfg.key, "seconds": time.perf_counter() - t0, "n_days": len(days),
            "n_fills": int(d["n_fills"].sum()), "pnl": float(d["pnl"].sum()),
            "settlement": float(d["settlement"].sum()), "edge_ref": float(d["edge_ref"].sum())}


def markouts_worker(a) -> tuple[pd.DataFrame, int]:
    """``runner.run_markouts`` with leave-out refits on one chunk of fills, ``a = (fills, currency, cache)`` or
    ``(fills, currency, cache, split)`` (split defaults to "design"); returns the markout columns and the chunk's
    truncated count."""
    from optmm import runner

    fills, currency, cache, *rest = a
    m = runner.run_markouts(fills, currency, cache, rest[0] if rest else "design", leaveout=True)
    n = int(m.attrs.get("truncated", 0))
    m.attrs = {}
    return m, n
