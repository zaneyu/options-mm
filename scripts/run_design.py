"""Design-period run: sizing, the bench gate, the grid, selection, rolling origin, the frozen set, markouts and
attribution. Outputs go to ``{out}/design/{CUR}/`` (``out`` defaults to the repo's ``results/``); the cache is
``config.cache_dir(out, "design", CUR)``.

Stages, in this order: ``prepare flow sizing bench grid select rolling frozen markouts attribution``. ETH runs only
``prepare flow sizing``. ``smoke=True`` shrinks the grid to fair {ssvi, mark} x h 2 x kappa {0, 1} x b 1 and skips
``bench`` and ``rolling``.

Files: ``flow.parquet``, ``sizing.csv``, ``bench.json``, ``grid_daily.parquet``, ``summary.csv``,
``selection.json``, ``rolling.csv``, ``rolling_summary.json``, ``frozen.json``, ``attribution.csv``,
``by_bucket.csv``, ``counts_chosen.json``; per configuration ``runs/{key}/`` (gitignored), with
``markouts.parquet`` for the frozen set.
"""

import argparse
import json
import math
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from optmm import attrib, config, lock, quote, report, runner, select, sim

STAGES = ("prepare", "flow", "sizing", "bench", "grid", "select", "rolling", "frozen", "markouts", "attribution")
ETH_STAGES = ("prepare", "flow", "sizing")
SMOKE_SKIP = ("bench", "rolling")
ROLES = ("chosen", "other_source", "kappa0", "kappa_alt")
BENCH_GATE_S = 120.0  # per configuration-month
SPLIT = "design"


def log(msg: str) -> None:
    print(f"[{pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M:%S}] {msg}", flush=True)


def smoke_cfgs(currency: str) -> list[sim.SimCfg]:
    return [sim.SimCfg(f, 2.0, k, 1.0, currency=currency) for f in ("ssvi", "mark") for k in (0.0, 1.0)]


def bench_cfgs(currency: str) -> list[sim.SimCfg]:
    """Four configurations spanning the grid's corners (both fair sources, narrow and wide h, every b)."""
    return [sim.SimCfg("ssvi", 2.0, 1.0, 1.0, currency=currency), sim.SimCfg("mark", 2.0, 1.0, 1.0, currency=currency),
            sim.SimCfg("ssvi", 1.0, 3.0, 0.5, currency=currency), sim.SimCfg("mark", 4.0, 0.0, 2.0, currency=currency)]


def _days(days) -> list[pd.Timestamp]:
    """``None``: every design day; a pair: the inclusive range; otherwise the days given."""
    if days is None:
        return lock.days(SPLIT)
    days = list(days)
    if len(days) == 2:
        return list(pd.date_range(lock._utc(days[0]).normalize(), lock._utc(days[1]).normalize(), freq="D"))
    return [lock._utc(d).normalize() for d in days]


def _pool(fn, args, processes: int) -> list:
    if processes <= 1 or len(args) <= 1:
        return [fn(a) for a in args]
    with ProcessPoolExecutor(processes, mp_context=mp.get_context("spawn")) as ex:
        return list(ex.map(fn, args))


def _write_json(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1, sort_keys=True, default=str) + "\n")


# ---------------------------------------------------------------- sizing file

def write_sizing(p: Path, sz: dict) -> None:
    rows = [(f"V_ref_b{b}", v) for b, v in enumerate(sz["V_ref"])] + [("G_ref", sz["G_ref"])]
    rows += [(f"med_vega_b{b}", v) for b, v in enumerate(sz["med_vega"])]
    rows += [(k, sz[k]) for k in ("med_gamma", "med_size", "Q", "pos_lim", "n_days", "n_orders")]
    p.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["name", "value"]).to_csv(p, index=False)


def read_sizing(p: Path) -> dict:
    v = dict(pd.read_csv(p).itertuples(index=False, name=None))
    return {"V_ref": tuple(float(v[f"V_ref_b{b}"]) for b in range(3)), "G_ref": float(v["G_ref"]),
            "med_vega": tuple(float(v[f"med_vega_b{b}"]) for b in range(3)), "med_gamma": float(v["med_gamma"]),
            "med_size": float(v["med_size"]), "Q": float(v["Q"]), "pos_lim": float(v["pos_lim"]),
            "n_days": int(v["n_days"]), "n_orders": int(v["n_orders"])}


def _qcfg_of(sz: dict):
    def qcfg(cfg: sim.SimCfg) -> quote.QuoteCfg:
        return quote.QuoteCfg(cfg.h, cfg.kappa, sz["Q"], sz["V_ref"], sz["G_ref"], sz["pos_lim"])
    return qcfg


# ---------------------------------------------------------------- stages

class Run:
    def __init__(self, currency, days, root, processes, smoke):
        self.cur, self.days, self.processes, self.smoke = currency, days, processes, smoke
        self.d = Path(root) / "design" / currency
        self.cache = config.cache_dir(root, SPLIT, currency)
        self.cfgs = smoke_cfgs(currency) if smoke else select.grid_cfgs(currency)

    @property
    def sizing_csv(self) -> Path:
        return self.d / "sizing.csv"

    def sizing(self) -> dict:
        runner.check_manifest(self.cache, sizing=self.sizing_csv, currency=self.cur)
        return read_sizing(self.sizing_csv)

    def daily(self, key: str) -> pd.DataFrame:
        return pd.read_parquet(self.d / "runs" / key / "daily.parquet")

    def frozen_keys(self) -> dict:
        fz = json.loads((self.d / "frozen.json").read_text())
        return {r: fz[r] for r in ROLES}

    # -- stages

    def prepare(self):
        runner.prepare(self.cur, self.days, self.cache, self.processes, SPLIT)

    def flow(self):
        args = [(self.cur, d, self.cache, runner._is_terminal(d, self.days)) for d in self.days]
        parts = _pool(select.flow_day_worker, args, self.processes)
        fl = pd.concat(parts, ignore_index=True)
        self.d.mkdir(parents=True, exist_ok=True)
        fl.to_parquet(self.d / "flow.parquet", index=False)
        log(f"flow: {len(fl)} in-scope orders on {fl['day'].nunique()} days")

    def sizing_stage(self):
        fl = pd.read_parquet(self.d / "flow.parquet")
        sz = select.sizing(fl, config.Q(self.cur))
        bad = [x for x in (*sz["V_ref"], sz["G_ref"]) if not (math.isfinite(x) and x > 0)]
        if bad:
            raise RuntimeError(f"sizing gives a non-positive or non-finite limit: {sz}")
        write_sizing(self.sizing_csv, sz)
        runner.check_manifest(self.cache, sizing=self.sizing_csv, currency=self.cur)
        log(f"sizing: V_ref {sz['V_ref']}, G_ref {sz['G_ref']:.6g}, med_size {sz['med_size']:.6g}")

    def bench(self) -> bool:
        sz = self.sizing()
        qc = _qcfg_of(sz)
        m0 = self.days[0].strftime("%Y-%m")
        mdays = [d for d in self.days if d.strftime("%Y-%m") == m0]
        cfgs = bench_cfgs(self.cur)
        for c in cfgs:  # time from scratch: drop any checkpoint of the bench days
            ck = self.cache / "runs" / runner.sizing_sha(qc(c))[:8] / c.key
            for d in mdays:
                (ck / f"{d.date()}.pkl").unlink(missing_ok=True)
        t0 = time.perf_counter()
        res = _pool(select.bench_worker, [(c, qc(c), mdays, self.cache, self.d / "runs" / "_bench") for c in cfgs],
                    self.processes)
        wall = time.perf_counter() - t0
        worst = max(r["seconds"] for r in res)
        per_month = worst * 30.4375 / len(mdays)
        ok = per_month <= BENCH_GATE_S
        out = {"month": m0, "n_days": len(mdays), "processes": self.processes, "configs": res, "wall_s": wall,
               "max_config_s": worst, "max_s_per_config_month": per_month, "gate_s": BENCH_GATE_S, "pass": ok,
               "grid_estimate_h": per_month * 12 * len(self.cfgs) / max(self.processes, 1) / 3600}
        _write_json(self.d / "bench.json", out)
        log(f"bench: {json.dumps(out, default=str)}")
        return ok

    def grid(self):
        sz = self.sizing()
        daily = runner.run_grid(self.cfgs, _qcfg_of(sz), self.days, self.cache, self.d, self.processes)
        daily.to_parquet(self.d / "grid_daily.parquet", index=False)
        log(f"grid: {daily['key'].nunique()} configurations x {daily.groupby('key').size().max()} days")

    def select_stage(self):
        daily = {c.key: self.daily(c.key) for c in self.cfgs}
        s = select.summarize(daily)
        s.to_csv(self.d / "summary.csv", index=False)
        chosen = select.pick(s)
        el = select.eligible(s)
        _write_json(self.d / "selection.json", {
            "chosen": chosen, "criterion": f"max HAC t ({select.HAC_LAGS} lags) of mean daily pnl",
            "fill_days_rule": f">= {select.FILL_DAYS_MIN}% of the grid maximum",
            "max_fill_days": int(s["fill_days"].max()), "n_configs": len(s), "n_eligible": int(el.sum()),
            "excluded": list(s.loc[~el, "key"]), "chosen_row": s.loc[s["key"] == chosen].iloc[0].to_dict()})
        log(f"select: chosen {chosen}")

    def rolling(self):
        daily = {c.key: self.daily(c.key) for c in self.cfgs}
        r = select.rolling(daily)
        r.to_csv(self.d / "rolling.csv", index=False)
        pooled = select.rolling_pooled(daily, r)
        _write_json(self.d / "rolling_summary.json", pooled)
        log(f"rolling: {json.dumps(pooled)}")

    def frozen(self):
        s = pd.read_csv(self.d / "summary.csv")
        chosen = json.loads((self.d / "selection.json").read_text())["chosen"]
        fz = select.frozen(s, chosen)
        sz = self.sizing()
        fz["configs"] = {r: asdict(select.parse_key(fz[r])) for r in ROLES}
        fz["sizing"] = {k: sz[k] for k in ("V_ref", "G_ref", "Q", "pos_lim")}
        fz["sizing_sha256"] = runner._sha256(self.sizing_csv)
        fz["currency"] = self.cur
        _write_json(self.d / "frozen.json", fz)
        log(f"frozen: {json.dumps({r: fz[r] for r in ROLES})}")

    def markouts(self):
        keys = list(dict.fromkeys(self.frozen_keys().values()))
        for key in keys:
            t0 = time.perf_counter()
            fills = pd.read_parquet(self.d / "runs" / key / "fills.parquet")
            month = pd.to_datetime(fills["t_ms"], unit="ms", utc=True).dt.strftime("%Y-%m")
            chunks = [fills[month == m] for m in sorted(month.unique())] or [fills]
            res = _pool(select.markouts_worker, [(c, self.cur, self.cache) for c in chunks], self.processes)
            mo = pd.concat([r[0] for r in res]) if res else pd.DataFrame()
            out = fills.join(mo) if len(mo) else fills
            runner._write_parquet(out, self.d / "runs" / key / "markouts.parquet")
            n_tr = sum(r[1] for r in res)
            n_lo = int(out["lo_sampled"].sum()) if "lo_sampled" in out.columns else 0
            _write_json(self.d / "runs" / key / "markouts.json",
                        {"n_fills": len(fills), "lo_sampled": n_lo, "truncated": n_tr})
            log(f"markouts: {key}: {len(fills)} fills ({n_lo} in the leave-out sample), {n_tr} truncated, "
                f"{time.perf_counter() - t0:.0f} s")

    def attribution(self):
        fz = self.frozen_keys()
        cols = [c for c in attrib.DAILY_COLS if c not in ("day", "vega_b0", "vega_b1", "vega_b2", "gamma_usd")]
        rows = []
        for key in dict.fromkeys(fz.values()):
            d = self.daily(key)
            sums = d[cols].sum()
            roles = [r for r in ROLES if fz[r] == key]
            rows.append({"role": roles[0], "roles": "+".join(roles), "key": key, "n_days": len(d),
                         **sums.to_dict(), "fill_days": int((d["n_fills"] > 0).sum())})
        a = pd.DataFrame(rows)
        a["settlement_over_pnl"] = a["settlement"] / a["pnl"]
        a.to_csv(self.d / "attribution.csv", index=False)
        ck = self.d / "runs" / fz["chosen"]
        f = ck / ("markouts.parquet" if (ck / "markouts.parquet").exists() else "fills.parquet")
        report.by_bucket(pd.read_parquet(f)).to_csv(self.d / "by_bucket.csv", index=False)
        counts = json.loads((ck / "counts.json").read_text())
        _write_json(self.d / "counts_chosen.json", {"key": fz["chosen"], "total": counts["total"],
                                                     "shares": counts["shares"], "by_bucket_source": f.name})
        c = a.iloc[0]
        log(f"attribution: chosen pnl {c['pnl']:.2f}, settlement {c['settlement']:.2f}, "
            f"edge_ref {c['edge_ref']:.2f} USD")


def main(currency="BTC", stages=None, smoke=False, days=None, out=None, processes=None, clear_cache=False) -> int:
    cur = currency.upper()
    allowed = ETH_STAGES if cur == "ETH" else STAGES
    want = list(allowed) if stages is None else list(stages)
    unknown = [s for s in want if s not in STAGES]
    if unknown:
        print(f"unknown stages {unknown}; stages are {' '.join(STAGES)}", file=sys.stderr)
        return 2
    if cur == "ETH" and any(s not in ETH_STAGES for s in want):
        print(f"ETH runs only {' '.join(ETH_STAGES)}", file=sys.stderr)
        return 2
    if smoke:
        want = [s for s in want if s not in SMOKE_SKIP]
    processes = (1 if smoke else 4) if processes is None else int(processes)
    root = Path(lock.REPO_ROOT) / "results" if out is None else Path(out)
    run = Run(cur, _days(days), root, processes, smoke)
    if clear_cache:
        runner.check_manifest(run.cache, clear=True, currency=cur)
    do = {"prepare": run.prepare, "flow": run.flow, "sizing": run.sizing_stage, "bench": run.bench,
          "grid": run.grid, "select": run.select_stage, "rolling": run.rolling, "frozen": run.frozen,
          "markouts": run.markouts, "attribution": run.attribution}
    log(f"run_design {cur}: stages {[s for s in STAGES if s in want]}, {len(run.days)} days "
        f"({run.days[0].date()} .. {run.days[-1].date()}), {processes} processes, smoke={smoke}")
    for s in STAGES:
        if s not in want:
            continue
        t0 = time.perf_counter()
        log(f"stage {s} ...")
        ok = do[s]()
        log(f"stage {s} done in {time.perf_counter() - t0:.1f} s")
        if s == "bench" and not ok:
            log(f"bench gate failed (> {BENCH_GATE_S} s per configuration-month): stopping")
            return 3
    return 0


def _cli(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--currency", default="BTC")
    p.add_argument("--stage", "--stages", dest="stages", nargs="+", choices=STAGES)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--days", nargs=2, metavar=("START", "END"))
    p.add_argument("--out", type=Path)
    p.add_argument("--processes", type=int)
    p.add_argument("--clear-cache", action="store_true")
    a = p.parse_args(argv)
    return main(a.currency, a.stages, a.smoke, a.days, a.out, a.processes, a.clear_cache)


if __name__ == "__main__":
    sys.exit(_cli())
