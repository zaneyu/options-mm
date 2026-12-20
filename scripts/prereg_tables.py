"""Pre-registration tables from the design outputs only (no store read, no holdout day).

Reads ``{out}/design/{CUR}/grid_daily.parquet`` and ``frozen.json`` (``out`` defaults to the repo's ``results/``) and
writes, next to them:

- ``coverage.csv``: per endpoint, the share of stationary-bootstrap resamples (mean block 5, 2000 sims, seed 0, centred,
  365 days) whose one-sided HAC (5 lags) bound covers 0. ``q1_pnl`` decides the method: ``hac`` at >= 0.90, else
  ``weekly`` (non-overlapping 7-day means from the split's first day, t-test).
- ``power.csv``: per endpoint and method, the design mean, sd, LRV (5 lags), weekly sd and the MDE at n_holdout = 365
  (``primary`` marks the chosen method). Endpoints: ``q1_pnl`` (chosen daily pnl), ``q2_diff`` (ssvi - mark: the
  ssvi configuration of chosen / other_source minus the mark one, whichever is chosen),
  ``q3_diff`` (kappa_alt - kappa0; Q3's MDE), and the secondary Q1 estimates ``sec_spread`` and ``sec_carry``
  (``optmm.infer.SECONDARY``).
- ``size.csv``: size under skew of ``q1_pnl`` for each method (iid resamples of the centred design values): the
  nominal bound's false-positive rate and the size-corrected critical value.
- ``delta.csv``: delta = 0.10 x the chosen configuration's design mean |daily sum edge_ref| (delta_Q3 = delta).

It records all of this under ``inference`` in ``frozen.json`` (rewritten in run_design's format; the other keys are
kept), and ``eth_sizing_sha256``, the sha256 of ``design/ETH/sizing.csv`` (the ETH sensitivity row's limits; None if
that file is absent, which run_holdout refuses). It copies the design cache manifest's ``code_sha256`` and
``frozen_cfg`` (``config.cache_dir(out, "design", CUR)/manifest.json``, the code the grid ran) into frozen.json as
``design_code_sha256`` and ``design_frozen_cfg``; B's unlock pins it, and the holdout refuses any other current code
(returns 2 without that manifest). Series are calendar-aligned from the split's first day
(``lock.DESIGN_START``), so the weekly means start there; a day the sim did not run is NaN (``weekly`` drops an all-NaN week). The sim writes a row for every day it
runs, no-fill days included (``sim._Day.run`` always closes the day).
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from volsurface import stats

from optmm import config, infer, lock, runner, select

ENDPOINTS = ("q1_pnl", "q2_diff", "q3_diff", *infer.SECONDARY)
DECIDES = "q1_pnl"


def _sha256(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _write_json(p: Path, obj) -> None:  # run_design's format
    p.write_text(json.dumps(obj, indent=1, sort_keys=True, default=str) + "\n")


def _series(daily: pd.DataFrame, key: str, cal: pd.DatetimeIndex) -> pd.DataFrame:
    d = daily[daily["key"] == key]
    if d.empty:
        raise ValueError(f"{key} has no rows in grid_daily.parquet")
    return d.set_index("day").sort_index().reindex(cal)


def q2_keys(fz: dict) -> dict:
    """``{"ssvi": key, "mark": key}`` of chosen and other_source (Q2 is ssvi - mark whichever is chosen)."""
    by_fair = {select.parse_key(fz[r]).fair: fz[r] for r in ("chosen", "other_source")}
    if set(by_fair) != {"ssvi", "mark"}:
        raise ValueError(f"chosen and other_source must be one ssvi and one mark configuration: {by_fair}")
    return by_fair


def endpoints(daily: pd.DataFrame, fz: dict) -> tuple[dict, pd.DataFrame]:
    """Calendar-aligned design series of every endpoint (NaN on a day either side lacks) and the chosen
    configuration's daily rows on that calendar."""
    days = pd.to_datetime(daily["day"], utc=True)
    if (days >= lock.HOLDOUT_START).any():
        raise ValueError("grid_daily.parquet has holdout days: the tables use design data only")
    daily = daily.assign(day=days.dt.normalize())
    cal = pd.date_range(lock.DESIGN_START, daily["day"].max(), freq="D")  # weekly means start at the split's day 1
    ch = _series(daily, fz["chosen"], cal)
    out = {"q1_pnl": ch["pnl"].to_numpy(float),
           "q2_diff": (_series(daily, q2_keys(fz)["ssvi"], cal)["pnl"]
                       - _series(daily, q2_keys(fz)["mark"], cal)["pnl"]).to_numpy(float),
           "q3_diff": (_series(daily, fz["kappa_alt"], cal)["pnl"]
                       - _series(daily, fz["kappa0"], cal)["pnl"]).to_numpy(float)}
    for name, spec in infer.SECONDARY.items():
        out[name] = sum(sign * ch[col] for col, sign in spec["terms"].items()).to_numpy(float)
    return out, ch


def _sd(a) -> float:
    a = a[np.isfinite(a)]
    return float(a.std(ddof=1)) if len(a) >= 2 else float("nan")


def main(currency="BTC", out=None) -> int:
    cur = currency.upper()
    root = Path(lock.REPO_ROOT) / "results" if out is None else Path(out)
    d = root / "design" / cur
    need = [d / "grid_daily.parquet", d / "frozen.json"]
    if any(not p.exists() for p in need):
        print(f"missing design outputs: {[str(p) for p in need if not p.exists()]}", file=sys.stderr)
        return 2
    man_p = config.cache_dir(root, "design", cur) / runner.MANIFEST
    if not man_p.is_file():
        print(f"missing the design cache manifest {man_p}: no record of the code the grid ran", file=sys.stderr)
        return 2
    man = json.loads(man_p.read_text())
    fz = json.loads((d / "frozen.json").read_text())
    series, ch = endpoints(pd.read_parquet(d / "grid_daily.parquet"), fz)
    n_h = infer.N_HOLDOUT

    cov = []
    for name in ENDPOINTS:
        x = series[name]
        cov.append({"endpoint": name, "n_design": int(np.isfinite(x).sum()), "n_holdout": n_h,
                    "mean_block": infer.COVERAGE_BLOCK, "n_sims": infer.COVERAGE_SIMS, "seed": 0, "lags": infer.LAGS,
                    "coverage": infer.coverage(x, n_h), "threshold": infer.COVERAGE_MIN,
                    "decides_method": name == DECIDES})
    cov = pd.DataFrame(cov)
    c_q1 = float(cov.loc[cov["endpoint"] == DECIDES, "coverage"].iloc[0])
    method = "hac" if c_q1 >= infer.COVERAGE_MIN else "weekly"

    power = []
    for name in ENDPOINTS:
        x = series[name]
        a = x[np.isfinite(x)]
        lrv = float(stats._lrv(a, infer.LAGS)) if len(a) >= 2 else float("nan")
        for m in infer.METHODS:
            power.append({"endpoint": name, "method": m, "primary": m == method, "n_design": len(a),
                          "design_mean": float(a.mean()) if len(a) else float("nan"), "design_sd": _sd(a),
                          "lrv": lrv, "weekly_sd": _sd(infer.weekly(x)), "n_weeks_design": len(infer.weekly(x)),
                          "n_holdout": n_h, "alpha": infer.ALPHA, "power": infer.POWER, "lags": infer.LAGS,
                          "mde": infer.mde(x, n_h, m)})
    power = pd.DataFrame(power)

    size = pd.DataFrame([{"endpoint": DECIDES, "primary": m == method, **infer.size_check(series[DECIDES], n_h,
                                                                                          method=m)}
                         for m in infer.METHODS])

    e = ch["edge_ref"].to_numpy(float)
    e = e[np.isfinite(e)]
    mean_abs = float(np.abs(e).mean()) if len(e) else float("nan")
    delta = pd.DataFrame([{"key": fz["chosen"], "n_days": len(e), "mean_abs_edge_ref": mean_abs,
                           "frac": infer.DELTA_FRAC, "delta": infer.DELTA_FRAC * mean_abs,
                           "delta_q3": infer.DELTA_FRAC * mean_abs}])

    files = {"coverage.csv": cov, "power.csv": power, "size.csv": size, "delta.csv": delta}
    for f, df in files.items():
        df.to_csv(d / f, index=False)

    prim = power[power["primary"]].set_index("endpoint")["mde"]
    sz = size[size["primary"]].iloc[0]
    fz["inference"] = {
        "method": method, "coverage": c_q1, "coverage_threshold": infer.COVERAGE_MIN,
        "coverage_mean_block": infer.COVERAGE_BLOCK, "coverage_n_sims": infer.COVERAGE_SIMS, "seed": 0,
        "lags": infer.LAGS, "alpha": infer.ALPHA, "power": infer.POWER, "n_holdout": n_h,
        "weekly": "non-overlapping 7-day means from the split's first day (a tail under 7 days folded into the last "
                  "week: 365 days give 51 weeks of 7 and one of 8), t-test, MDE with m = n_holdout // 7",
        "delta": float(delta["delta"].iloc[0]), "delta_q3": float(delta["delta_q3"].iloc[0]),
        "delta_rule": f"{infer.DELTA_FRAC} x mean |daily sum edge_ref| of the chosen configuration (design)",
        "mde": {k: float(v) for k, v in prim.items()},
        "crit_nominal": float(sz["crit_nominal"]), "crit_size_corrected": float(sz["crit"]),
        "fpr_nominal": float(sz["fpr"]), "size_n_sims": int(sz["n_sims"]),
        "q2": "two-sided paired HAC (5 lags) 95% CI of daily pnl ssvi - mark (the ssvi and mark configurations of "
              "chosen / other_source, whichever is chosen); a claim only if it excludes 0",
        "q2_ssvi": q2_keys(fz)["ssvi"], "q2_mark": q2_keys(fz)["mark"],
        "q3": {"n_boot": infer.Q3_BOOT, "mean_block": infer.Q3_BLOCK, "seed": 0, "mde_endpoint": "q3_diff"},
        "secondary": {k: v["label"] + ": " + " ".join(f"{'+' if s > 0 else '-'}{c}" for c, s in v["terms"].items())
                      for k, v in infer.SECONDARY.items()},
        "tables_sha256": {f: _sha256(d / f) for f in files},
    }
    eth = root / "design" / "ETH" / "sizing.csv"  # the ETH sensitivity row's limits, pinned with the prereg
    fz["eth_sizing_sha256"] = _sha256(eth) if eth.is_file() else None
    fz["design_code_sha256"], fz["design_frozen_cfg"] = man["code_sha256"], man["frozen_cfg"]
    _write_json(d / "frozen.json", fz)
    print(f"prereg_tables {cur}: method {method} (coverage {c_q1:.3f}), delta {fz['inference']['delta']:.6g}, "
          f"mde {fz['inference']['mde']}, size-corrected crit {fz['inference']['crit_size_corrected']:.4g}")
    return 0


def _cli(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--currency", default="BTC")
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    return main(a.currency, a.out)


if __name__ == "__main__":
    sys.exit(_cli())
