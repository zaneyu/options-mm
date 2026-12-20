"""Holdout run of the frozen set: the three pre-registered questions, the sensitivity rows and the descriptive tables.

Outputs go to ``{out}/holdout/BTC/`` (``out`` defaults to the repo's ``results/``); the caches are
``config.cache_dir(out, "holdout", CUR)`` for BTC and ETH. ``smoke=True`` runs only the last ``SMOKE_DAYS`` holdout
days (so the terminal day is exercised), with one process, into ``{out}/holdout_smoke/BTC/`` and the caches
``{out}/cache/holdout_smoke/{CUR}``, so it never touches the real outputs, caches or checkpoints. Smoke refuses
(``smoke_refusal``) unless ``OPTMM_SYNTHETIC_STORE=1`` (test fixtures only) and ``VOLSURFACE_DATA`` points at a
synthetic store, never a real one: on real data it would show holdout days outside the recorded run.

**Gate** (``refusal``; ``main`` returns 1 and writes nothing):

- B's ``HOLDOUT_UNLOCK`` exists (``lock.is_unlocked``) and holds the pins B's ``unlock_holdout`` writes after
  checking the committed prereg: ``frozen.json sha256: <hex>`` and ``design_code_sha256: <hex>``;
- the sha256 of ``{out}/design/BTC/frozen.json`` is the pinned one (the working-tree prereg is not consulted: it may
  be edited after the unlock);
- frozen.json's ``design_code_sha256`` (the design cache's code, copied by ``prereg_tables``) is the pinned one and
  equals the current ``config.code_sha256()``: the frozen keys run on the code that produced their design t;
- ``{out}/design/BTC/sizing.csv`` still has frozen.json's ``sizing_sha256``;
- frozen.json has the four roles and the ``inference`` block written by ``prereg_tables`` (method, delta, MDEs and
  the size-corrected critical value are used from there, never recomputed on holdout data);
- ``{out}/design/ETH/sizing.csv`` exists with frozen.json's ``eth_sizing_sha256`` (written by ``prereg_tables``).

**Never rerun.** Each finished stage is recorded in ``stages.json`` with the sha256 of its output files. Without
``resume``, ``main`` refuses (1) if ``summary.json`` exists or a requested stage is already finished. With
``resume`` it refuses if a finished stage's outputs changed or it ran under other code (``code_sha256`` and
``script_sha256``, recorded per stage), and otherwise runs only the unfinished stages.

Stages, in this order:

- ``prepare``: asserts that A's trades, ``{CUR}-PERPETUAL`` and ``{CUR}_USDC`` day files exist for every day and both
  currencies (A's store skips a missing file, which would run as a zero-flow day) and records their row counts
  (``store_days`` in ``stages.json``); then the BTC and ETH holdout day caches and hourly fits;
- ``frozen``: chosen, other_source and the Q3 variant that is not the chosen one (the distinct keys of the four
  roles; the Q3 pair aliases the chosen run) -> ``frozen_daily.parquet``;
- ``sensitivity``: the chosen configuration at q 0 and 1, L 5 and 60 s, combos in, crossed sides withdrawn, and ETH
  (ETH sizing from ``design/ETH/sizing.csv``) -> ``sensitivity_daily.parquet``;
- ``markouts``: leave-out markouts of the frozen runs (delta on every fill, theta/vol on the 5% sample) ->
  ``runs/{key}/markouts.parquet`` and ``markouts.csv`` (per-fill means);
- ``endpoints``: Q1 (pre-registered bound, size-corrected bound, verdict), the two secondaries with HAC CIs, the
  liquidation row (the chosen run's terminal book crossing h; a labelled sensitivity), Q2 (ssvi - mark, paired HAC
  CI) and Q3 -> ``endpoints.json``; the identity decomposition of every frozen run -> ``decomposition.csv``;
- ``descriptive``: ``by_bucket.csv`` (chosen; edges as sums and per fill, markouts as per-fill means, never sampled
  sums), ``sensitivity.csv`` (each row with a HAC CI and, for BTC rows, the paired difference to chosen) and
  ``counts.json`` (counts and shares of every run);
- ``summary``: ``summary.json``, with the lines of ``HOLDOUT_UNLOCK`` and ``git rev-parse HEAD`` of B's repo root
  (``"no-git"`` where it is not a git repo, as on the box's rsynced copy: record the Mac's HEAD before rsync).

``--clear-cache`` is refused once any stage has finished: it would delete the terminal checkpoint ``endpoints``
reads, and only a rerun of the frozen runs could restore it.

Every daily series is indexed on the full holdout calendar (``CAL``, 2025-12-01 .. 2026-11-30), NaN on a day the
sim did not run (it writes a row for every day it runs, no-fill days included). Per-run frames go to ``runs/{key}/``
(gitignored).
"""

import argparse
import hashlib
import importlib.util
import json
import math
import os
import pickle
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from volsurface import periods, stats, store
from volsurface.attribution import TERMS

from optmm import attrib, config, infer, lock, markouts, report, runner, select


def _load_script(name):
    spec = importlib.util.spec_from_file_location(f"_{name}", Path(__file__).resolve().parent / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_design = _load_script("run_design")
_unlock = _load_script("unlock_holdout")
log, _pool, _write_json = _design.log, _design._pool, _design._write_json

STAGES = ("prepare", "frozen", "sensitivity", "markouts", "endpoints", "descriptive", "summary")
OUTPUTS = {"prepare": [], "frozen": ["frozen_daily.parquet"], "sensitivity": ["sensitivity_daily.parquet"],
           "markouts": ["markouts.csv"], "endpoints": ["endpoints.json", "decomposition.csv"],
           "descriptive": ["by_bucket.csv", "sensitivity.csv", "counts.json"], "summary": ["summary.json"]}
ROLES = ("chosen", "other_source", "kappa0", "kappa_alt")
CUR = "BTC"
CURRENCIES = ("BTC", "ETH")
SPLIT = "holdout"
SMOKE_DAYS = 2
PROGRESS = "stages.json"
CAL = pd.date_range(lock.HOLDOUT_START, lock.HOLDOUT_END.normalize(), freq="D")
SENSITIVITY = {"q0": {"q": 0.0}, "q1": {"q": 1.0}, "L5": {"L_s": 5.0}, "L60": {"L_s": 60.0},
               "combos": {"combos": True}, "crossed_withdraw": {"crossed": "withdraw"}, "eth": {"currency": "ETH"}}
SUM_COLS = [c for c in attrib.DAILY_COLS if c not in ("day", "vega_b0", "vega_b1", "vega_b2", "gamma_usd")]
COSTS = ("fee_option", "fee_hedge", "slip_hedge", "fee_delivery")
SMOKE_ENV = "OPTMM_SYNTHETIC_STORE"  # test-only: the store_root fixture sets it to "1"
SCRIPT_FILES = (Path(__file__).resolve(), Path(__file__).resolve().parent / "run_design.py",
                Path(__file__).resolve().parent / "unlock_holdout.py",
                *(Path(m.__file__).resolve() for m in (infer, report, select)))
LIQ_LABEL = "sensitivity: the terminal book liquidated across h (longs at sigma_ref - h, shorts at sigma_ref + h)"


def _sha256(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ---------------------------------------------------------------- gate and progress

def unlock_record() -> dict | None:
    """The pins of B's ``HOLDOUT_UNLOCK`` (``unlock_holdout.parse``); None if it is missing or holds no pins."""
    p = Path(lock.REPO_ROOT) / lock.UNLOCK_FILE
    return _unlock.parse(p.read_text()) if p.is_file() else None


def unlock_lines() -> list[str]:
    return (Path(lock.REPO_ROOT) / lock.UNLOCK_FILE).read_text().splitlines()


def git_head() -> str:
    """``git rev-parse HEAD`` of B's repo root, or "no-git" where the root is not itself a git work tree (the box's
    rsynced copy; a parent directory's repo does not count)."""
    root = Path(lock.REPO_ROOT).resolve()
    try:
        top = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=root, capture_output=True, text=True)
        if top.returncode != 0 or Path(top.stdout.strip()).resolve() != root:
            return "no-git"
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True)
    except OSError:
        return "no-git"
    return head.stdout.strip() if head.returncode == 0 else "no-git"


def refusal(currency: str, root) -> str | None:
    """Why the holdout may not run from ``{root}/design/{currency}``, or None (see the module docstring)."""
    if not lock.is_unlocked():
        return f"the holdout is locked: no {lock.UNLOCK_FILE} at {lock.REPO_ROOT}"
    rec = unlock_record()
    if rec is None:
        return (f"{lock.UNLOCK_FILE} at {lock.REPO_ROOT} pins no frozen.json sha256 and design code "
                "(unlock with B's scripts/unlock_holdout.py)")
    d = Path(root) / "design" / currency
    fz_p, sz_p = d / "frozen.json", d / "sizing.csv"
    missing = [str(p) for p in (fz_p, sz_p) if not p.is_file()]
    if missing:
        return f"missing design outputs {missing}"
    have = _sha256(fz_p)
    if have != rec["frozen_sha256"]:
        return f"frozen.json sha256 {have} is not the one {lock.UNLOCK_FILE} pins ({rec['frozen_sha256']})"
    fz = json.loads(fz_p.read_text())
    if fz.get("design_code_sha256") != rec["design_code_sha256"]:
        return (f"frozen.json's design_code_sha256 {fz.get('design_code_sha256')} is not the design code "
                f"{lock.UNLOCK_FILE} pins ({rec['design_code_sha256']})")
    now = config.code_sha256()
    if now != rec["design_code_sha256"]:
        return (f"code_sha256 {now} is not the design code {rec['design_code_sha256']} that produced the frozen "
                "selection (a sim module, config or A changed: rerun the design before the holdout)")
    if fz.get("sizing_sha256") != _sha256(sz_p):
        return "sizing.csv is not the one frozen.json records (sizing_sha256)"
    if any(r not in fz for r in ROLES) or "inference" not in fz:
        return "frozen.json lacks the frozen roles or the inference block (run prereg_tables before the prereg)"
    eth = Path(root) / "design" / "ETH" / "sizing.csv"
    if not eth.is_file():
        return f"missing {eth} (the ETH sensitivity row's limits)"
    if fz.get("eth_sizing_sha256") != _sha256(eth):
        return "design/ETH/sizing.csv is not the one frozen.json records (eth_sizing_sha256)"
    return None


STORE_FILES = {"trades": "trades/{cur}/option", "perp": "candles/{cur}-PERPETUAL", "usdc": "candles/{cur}_USDC"}


def store_days(days, currencies=CURRENCIES) -> dict:
    """``{cur: {kind: {date: rows}}}`` of A's trades, perp and USDC day files for ``days`` (located as A's store
    does: ``{data_root}/{A's split}/{subdir}/{date}.parquet``). RuntimeError listing every missing file: A's store
    skips a missing file, and the day would run with no flow."""
    out, missing = {}, []
    for cur in currencies:
        out[cur] = {k: {} for k in STORE_FILES}
        for day in days:
            for k, sub in STORE_FILES.items():
                f = store.data_root() / periods.split_of(day) / sub.format(cur=cur) / f"{day.date()}.parquet"
                if f.is_file():
                    out[cur][k][str(day.date())] = int(pq.ParquetFile(f).metadata.num_rows)
                else:
                    missing.append(str(f))
    if missing:
        raise RuntimeError(f"{len(missing)} store day files missing: {missing}")
    return out


def _real_roots() -> set[Path]:
    home = Path.home()
    roots = [home / "vol-surface-data", home / "options-mm-data", Path(periods.REPO_ROOT) / "data"]
    if os.environ.get("OPTMM_DATA"):
        roots.append(Path(os.environ["OPTMM_DATA"]))
    return {p.expanduser().resolve() for p in roots}


def smoke_refusal() -> str | None:
    """Why ``--smoke`` may not run, or None. Smoke records nothing in the real ledger, so on real data it would be a
    look at holdout days outside the pre-registered run: it needs ``OPTMM_SYNTHETIC_STORE=1`` (set by the test
    fixtures only) and ``VOLSURFACE_DATA`` set to a root that is none of the real stores ($HOME/vol-surface-data,
    $HOME/options-mm-data, $OPTMM_DATA, A's default <A repo>/data)."""
    if os.environ.get(SMOKE_ENV) != "1":
        return f"--smoke runs only on a synthetic store ({SMOKE_ENV}=1 is test-only)"
    v = os.environ.get("VOLSURFACE_DATA")
    if not v:
        return "--smoke needs VOLSURFACE_DATA set to a synthetic store (unset reads A's real default store)"
    if Path(v).expanduser().resolve() in _real_roots():
        return f"--smoke refuses the real store {v}"
    return None


def _code_shas() -> dict:
    """``code_sha256`` (the sim modules, B's configs, A) and ``script_sha256`` (this script, run_design, infer,
    report, select): a resumed stage must run the code the finished ones ran."""
    h = hashlib.sha256()
    for f in SCRIPT_FILES:
        h.update(f.name.encode() + b"\0" + f.read_bytes() + b"\0")
    return {"code_sha256": config.code_sha256(), "script_sha256": h.hexdigest()}


def _progress(d: Path) -> dict:
    f = d / PROGRESS
    return json.loads(f.read_text()) if f.exists() else {}


def _record(d: Path, stage: str, files, extra: dict | None = None) -> None:
    p = _progress(d)
    p[stage] = {"finished": str(pd.Timestamp.now(tz="UTC")), "outputs": {f: _sha256(d / f) for f in files},
                **_code_shas(), **(extra or {})}
    _write_json(d / PROGRESS, p)


def _changed(d: Path, done: dict) -> list[str]:
    """Finished outputs that changed, and finished stages run under other code than the current."""
    bad = [f"{s}: {f}" for s, v in done.items() for f, h in v["outputs"].items()
           if not (d / f).is_file() or _sha256(d / f) != h]
    now = _code_shas() if done else {}
    return bad + [f"{s}: {k}" for s, v in done.items() for k, h in now.items() if v.get(k) != h]


# ---------------------------------------------------------------- series and endpoints

def series(daily: pd.DataFrame, key: str, col: str = "pnl") -> np.ndarray:
    """``col`` of ``key``'s daily rows on the full holdout calendar ``CAL`` (NaN on a day without a row)."""
    d = daily[daily["key"] == key]
    if d.empty:
        raise ValueError(f"{key} has no daily rows")
    day = pd.to_datetime(d["day"], utc=True).dt.normalize()
    if ((day < CAL[0]) | (day > CAL[-1])).any():
        raise ValueError(f"{key} has rows outside the holdout")
    if day.duplicated().any():
        raise ValueError(f"{key} has duplicate days")
    return pd.Series(d[col].to_numpy(float), index=day.to_numpy()).reindex(CAL).to_numpy(float)


def _stats(x) -> dict:
    a = np.asarray(x, dtype=float)
    a = a[np.isfinite(a)]
    n = len(a)
    with np.errstate(all="ignore"):
        t = float(stats.hac_t(a, infer.LAGS)) if n >= 2 else math.nan
    return {"n": n, "mean": float(a.mean()) if n else math.nan, "sd": float(a.std(ddof=1)) if n >= 2 else math.nan,
            "sum": float(a.sum()), "hac_t": t}


def _ci(x) -> dict:
    lo, hi = infer.hac_ci(x)
    return {"ci_lo": lo, "ci_hi": hi, "ci_level": 0.95}


def _lower_crit(x, method: str, crit: float) -> float:
    return infer.hac_lower(x, crit=crit) if method == "hac" else infer.weekly_lower(x, crit=crit)


def endpoints(daily: pd.DataFrame, fz: dict, liquidation: float, smoke: bool = False) -> dict:
    """Q1, its liquidation row, the secondaries, Q2 and Q3 from the frozen runs' daily rows (``key``, ``day`` and
    the attribution columns), with the pre-registered method, delta, MDEs and critical value of ``fz["inference"]``.
    ``liquidation`` (USD, <= 0) is added to the chosen run's last day for the liquidation row. Only under ``smoke``
    (a few days) is a non-finite Q1 input reported as "not computable"; on the real run ``decide_q1`` raises."""
    inf = fz["inference"]
    method, crit, mdes = inf["method"], inf["crit_size_corrected"], inf["mde"]
    ch = fz["chosen"]
    x = series(daily, ch)
    lower = infer.lower(x, method)
    ok = not smoke or all(math.isfinite(v) for v in (lower, mdes["q1_pnl"], inf["delta"]))
    q1 = {"key": ch, "method": method, **_stats(x), "lower": lower, "lower_size_corrected": _lower_crit(x, method, crit),
          "crit_size_corrected": crit, "mde": mdes["q1_pnl"], "delta": inf["delta"],
          "verdict": infer.decide_q1(lower, mdes["q1_pnl"], inf["delta"]) if ok else "not computable"}
    sec = {}
    for name, spec in infer.SECONDARY.items():
        s = sum(sign * series(daily, ch, col) for col, sign in spec["terms"].items())
        sec[name] = {"label": spec["label"], "terms": spec["terms"], **_stats(s), **_ci(s),
                     "lower": infer.lower(s, method), "mde": mdes.get(name)}
    xl = x.copy()
    fin = np.flatnonzero(np.isfinite(xl))
    if len(fin):
        xl[fin[-1]] += liquidation
    liq = {"label": LIQ_LABEL, "key": ch, "h": select.parse_key(ch).h, "adj": float(liquidation), **_stats(xl),
           "lower": infer.lower(xl, method)}
    by_fair = {select.parse_key(fz[r]).fair: fz[r] for r in ("chosen", "other_source")}
    if set(by_fair) != {"ssvi", "mark"}:
        raise ValueError(f"chosen and other_source must be one ssvi and one mark configuration: {by_fair}")
    diff = series(daily, by_fair["ssvi"]) - series(daily, by_fair["mark"])
    q2 = {"ssvi": by_fair["ssvi"], "mark": by_fair["mark"], "diff": "ssvi - mark", **infer.q2(diff)}
    q3 = {"kappa_alt": fz["kappa_alt"], "kappa0": fz["kappa0"],
          **infer.q3(series(daily, fz["kappa_alt"]), series(daily, fz["kappa0"]), inf["delta_q3"], mdes["q3_diff"],
                     method)}
    return {"method": method, "calendar": {"start": str(CAL[0].date()), "end": str(CAL[-1].date()), "n": len(CAL)},
            "q1": q1, "q1_liquidation": liq, "secondary": sec, "q2": q2, "q3": q3}


def decomposition(daily: pd.DataFrame, roles: dict) -> pd.DataFrame:
    """Per distinct frozen key: the holdout sums of the daily identity's terms, ``identity_residual`` (pnl minus
    edge_ref + the nine terms + settlement + basis - costs) and ``fill_days``. Funding is reported, not netted."""
    rows = []
    for key in dict.fromkeys(roles.values()):
        d = daily[daily["key"] == key]
        s = d[SUM_COLS].sum()
        ident = s["edge_ref"] + sum(s[t] for t in TERMS) + s["settlement"] + s["basis"] - sum(s[c] for c in COSTS)
        rows.append({"key": key, "roles": "+".join(r for r in ROLES if roles[r] == key), "n_days": len(d),
                     **s.to_dict(), "identity_residual": float(s["pnl"] - ident),
                     "fill_days": int((d["n_fills"] > 0).sum())})
    return pd.DataFrame(rows)


def markout_row(f: pd.DataFrame) -> dict:
    """Per-fill means of a run's markouts: ``{c}_mean`` over the fills where ``c`` is finite (``{c}_n``; for theta and
    vol only the leave-out sample), and ``edge_ref_per_fill``."""
    row = {"n_fills": len(f), "n_lo": int(f["lo_sampled"].sum()) if "lo_sampled" in f.columns else 0,
           "edge_ref_per_fill": float(f["edge_ref"].mean()) if len(f) else math.nan}
    for c in markouts.COLS:
        v = f[c].to_numpy(float) if c in f.columns else np.zeros(0)
        v = v[np.isfinite(v)]
        row[f"{c}_n"] = len(v)
        row[f"{c}_mean"] = float(v.mean()) if len(v) else math.nan
    return row


def by_bucket_means(f: pd.DataFrame) -> pd.DataFrame:
    """``report.by_bucket`` with the markouts as per-fill means (``{c}_mean`` over ``{c}_n`` fills where finite; the
    sampled theta/vol sums are dropped, never shown beside edge) and the edges also per fill: edge_ref and edge_own
    over all ``n`` fills, edge_mark and ``edge_ref_marked`` over the ``n_mark`` fills that have a mark. Theta and vol
    at each hour are kept only on the fills where both are finite (a leave-out fit without params leaves vol NaN), so
    ``mo_th{j}_mean + mo_vol{j}_mean`` is one population's mean."""
    f = f.copy()
    for j in markouts.HOURS:
        th, vol = f"mo_th{j}", f"mo_vol{j}"
        if th in f.columns and vol in f.columns:
            both = f[th].notna() & f[vol].notna()
            f.loc[~both, [th, vol]] = np.nan
    s = report.by_bucket(f)
    ind = f.copy()
    for c in markouts.COLS:
        if c in f.columns:
            ind[c] = f[c].notna().astype(float)
    n = report.by_bucket(ind)
    out = s[["by", "level", "n", "qty", *report.EDGES, "n_mark", "edge_ref_marked", "n_lo"]].copy()
    for e in ("edge_ref", "edge_own"):
        out[f"{e}_per_fill"] = s[e] / s["n"]
    for e in ("edge_mark", "edge_ref_marked"):
        out[f"{e}_per_fill"] = s[e] / s["n_mark"].where(s["n_mark"] > 0)
    for c in markouts.COLS:
        out[f"{c}_n"] = n[c].fillna(0).astype(int)
        out[f"{c}_mean"] = s[c] / n[c]
    return out


# ---------------------------------------------------------------- stages

class Run:
    def __init__(self, root, processes: int, smoke: bool):
        self.root, self.processes, self.smoke = Path(root), processes, smoke
        self.design = self.root / "design"
        self.d = _out_dir(self.root, smoke)
        self.days = lock.days(SPLIT)[-SMOKE_DAYS:] if smoke else lock.days(SPLIT)
        self.fz = json.loads((self.design / CUR / "frozen.json").read_text())
        self.roles = {r: self.fz[r] for r in ROLES}
        self.frozen_keys = list(dict.fromkeys(self.roles.values()))
        self.chosen = select.parse_key(self.fz["chosen"])
        self.sens = {n: replace(self.chosen, **kw) for n, kw in SENSITIVITY.items()}

    def cache(self, cur: str) -> Path:
        return config.cache_dir(self.root, "holdout_smoke" if self.smoke else SPLIT, cur)

    def qcfg(self, cfg):
        csv = self.design / cfg.currency / "sizing.csv"
        runner.check_manifest(self.cache(cfg.currency), sizing=csv, currency=cfg.currency)
        return _design._qcfg_of(_design.read_sizing(csv))(cfg)

    def _run(self, cfgs) -> list[pd.DataFrame]:
        jobs = [(c, self.qcfg(c), self.days, self.cache(c.currency), self.d) for c in cfgs]
        return _pool(runner._grid_worker, jobs, self.processes)

    def _roles_of(self, key: str) -> str:
        return "+".join(r for r in ROLES if self.roles[r] == key)

    # -- stages

    def prepare(self) -> dict:
        counts = store_days(self.days)
        log(f"prepare: store day files present for {len(self.days)} days x {CURRENCIES}")
        for cur in CURRENCIES:
            runner.prepare(cur, self.days, self.cache(cur), self.processes, SPLIT)
            log(f"prepare: {cur} {len(self.days)} days")
        return {"store_days": counts}

    def frozen(self):
        cfgs = [select.parse_key(k) for k in self.frozen_keys]
        res = self._run(cfgs)
        df = pd.concat([r.assign(key=c.key, roles=self._roles_of(c.key)) for r, c in zip(res, cfgs, strict=True)],
                       ignore_index=True)
        runner._write_parquet(df, self.d / "frozen_daily.parquet")
        log(f"frozen: {self.roles}; pnl sums {df.groupby('key')['pnl'].sum().to_dict()}")

    def sensitivity(self):
        names, cfgs = list(self.sens), list(self.sens.values())
        res = self._run(cfgs)
        df = pd.concat([r.assign(key=c.key, row=n) for r, c, n in zip(res, cfgs, names, strict=True)],
                       ignore_index=True)
        runner._write_parquet(df, self.d / "sensitivity_daily.parquet")
        log(f"sensitivity: {dict(zip(names, (c.key for c in cfgs), strict=True))}")

    def markouts(self):
        rows = []
        for key in self.frozen_keys:
            t0 = time.perf_counter()
            cur = select.parse_key(key).currency
            fills = pd.read_parquet(self.d / "runs" / key / "fills.parquet")
            month = pd.to_datetime(fills["t_ms"], unit="ms", utc=True).dt.strftime("%Y-%m")
            chunks = [fills[month == m] for m in sorted(month.unique())] or [fills]
            res = _pool(select.markouts_worker, [(c, cur, self.cache(cur), SPLIT) for c in chunks], self.processes)
            mo = pd.concat([r[0] for r in res]) if res else pd.DataFrame()
            out = fills.join(mo) if len(mo) else fills
            runner._write_parquet(out, self.d / "runs" / key / "markouts.parquet")
            n_tr = sum(r[1] for r in res)
            row = {"key": key, "roles": self._roles_of(key), "truncated": n_tr, **markout_row(out)}
            _write_json(self.d / "runs" / key / "markouts.json", row)
            rows.append(row)
            log(f"markouts: {key}: {row['n_fills']} fills ({row['n_lo']} in the leave-out sample), {n_tr} truncated, "
                f"{time.perf_counter() - t0:.0f} s")
        pd.DataFrame(rows).to_csv(self.d / "markouts.csv", index=False)

    def liquidation(self) -> float:
        """``liquidation_adj`` of the chosen run's book after the holdout's last day, at its closing mark, h = the
        chosen h. Read from that day's checkpoint, which must be this run's (same segment start, terminal)."""
        cfg, last = self.chosen, self.days[-1]
        if not runner._is_terminal(last, self.days):
            raise RuntimeError(f"{last.date()} is not the holdout's terminal day")
        qc = self.qcfg(cfg)
        f = self.cache(cfg.currency) / "runs" / runner.sizing_sha(qc)[:8] / cfg.key / f"{last.date()}.pkl"
        ck = pickle.loads(f.read_bytes())
        if ck["tag"] != runner._tag(self.days, len(self.days) - 1, True, ""):
            raise RuntimeError(f"{f} is not this run's terminal checkpoint: {ck['tag']}")
        acct = ck["state"].acct
        return float(acct.liquidation_adj(acct.mk, cfg.h))

    def endpoints(self):
        daily = pd.read_parquet(self.d / "frozen_daily.parquet")
        e = endpoints(daily, self.fz, self.liquidation(), self.smoke)
        _write_json(self.d / "endpoints.json", e)
        decomposition(daily, self.roles).to_csv(self.d / "decomposition.csv", index=False)
        log(f"endpoints: Q1 {e['q1']['verdict']} (mean {e['q1']['mean']:.2f}, lower {e['q1']['lower']:.2f} USD/day); "
            f"Q2 [{e['q2']['lo']:.2f}, {e['q2']['hi']:.2f}]; Q3 {e['q3']['verdict']}")

    def sensitivity_table(self) -> pd.DataFrame:
        fd = pd.read_parquet(self.d / "frozen_daily.parquet")
        sd = pd.read_parquet(self.d / "sensitivity_daily.parquet")
        base = series(fd, self.chosen.key)
        rows = []
        for name, key, df in [("chosen", self.chosen.key, fd), *((n, c.key, sd) for n, c in self.sens.items())]:
            x = series(df, key)
            d = df[df["key"] == key]
            row = {"row": name, "key": key, **_stats(x), **_ci(x), "fill_days": int((d["n_fills"] > 0).sum()),
                   "n_fills": int(d["n_fills"].sum()), "edge_ref": float(d["edge_ref"].sum())}
            if name != "chosen" and select.parse_key(key).currency == CUR:
                dx = x - base
                lo, hi = infer.hac_ci(dx)
                row.update({"diff_mean": _stats(dx)["mean"], "diff_ci_lo": lo, "diff_ci_hi": hi})
            rows.append(row)
        return pd.DataFrame(rows)

    def descriptive(self):
        ck = self.d / "runs" / self.chosen.key
        f = ck / ("markouts.parquet" if (ck / "markouts.parquet").exists() else "fills.parquet")
        by_bucket_means(pd.read_parquet(f)).to_csv(self.d / "by_bucket.csv", index=False)
        self.sensitivity_table().to_csv(self.d / "sensitivity.csv", index=False)
        counts = {}
        for key in [*self.frozen_keys, *(c.key for c in self.sens.values())]:
            c = json.loads((self.d / "runs" / key / "counts.json").read_text())
            counts[key] = {"total": c["total"], "shares": c["shares"]}
        _write_json(self.d / "counts.json", {"by_bucket_source": f.name, "runs": counts})
        log(f"descriptive: by_bucket from {f.name}, {len(counts)} runs' counts")

    def summary(self):
        d = self.d

        def recs(name):
            p = d / name
            return pd.read_csv(p).to_dict(orient="records") if p.exists() else None

        s = {"currency": CUR, "split": SPLIT, "smoke": self.smoke,
             "days": {"first": str(self.days[0].date()), "last": str(self.days[-1].date()), "n": len(self.days)},
             "prereg_frozen_sha256": _sha256(self.design / CUR / "frozen.json"),
             "sizing_sha256": {c: _sha256(self.design / c / "sizing.csv") for c in CURRENCIES
                               if (self.design / c / "sizing.csv").exists()},
             "code_sha256": config.code_sha256(), "holdout_unlock": unlock_lines(), "git_head": git_head(),
             "frozen": self.roles,
             "sensitivity_keys": {n: c.key for n, c in self.sens.items()}, "inference": self.fz["inference"],
             "endpoints": json.loads((d / "endpoints.json").read_text()), "decomposition": recs("decomposition.csv"),
             "markouts": recs("markouts.csv"), "sensitivity": recs("sensitivity.csv"),
             "counts": json.loads((d / "counts.json").read_text()) if (d / "counts.json").exists() else None,
             "stages": _progress(d)}
        _write_json(d / "summary.json", s)
        log(f"summary: {d / 'summary.json'}")


def _out_dir(root: Path, smoke: bool) -> Path:
    return Path(root) / ("holdout_smoke" if smoke else "holdout") / CUR


def main(currency="BTC", stages=None, smoke=False, out=None, processes=None, clear_cache=False,
         resume=False) -> int:
    cur = currency.upper()
    want = list(STAGES) if stages is None else list(stages)
    unknown = [s for s in want if s not in STAGES]
    if unknown:
        print(f"unknown stages {unknown}; stages are {' '.join(STAGES)}", file=sys.stderr)
        return 2
    if cur != CUR:
        print(f"the holdout runs BTC's frozen set; ETH is its sensitivity row (--currency {CUR})", file=sys.stderr)
        return 2
    root = Path(lock.REPO_ROOT) / "results" if out is None else Path(out)
    why = (smoke_refusal() if smoke else None) or refusal(cur, root)
    if why:
        print(f"refused: {why}", file=sys.stderr)
        return 1
    d = _out_dir(root, smoke)
    done = _progress(d)
    if resume:
        bad = _changed(d, done)
        if bad:
            print(f"refused: finished outputs changed since they were recorded: {bad}", file=sys.stderr)
            return 1
        finished = set(done) | ({"summary"} if (d / "summary.json").exists() else set())
        skip = [s for s in want if s in finished]
        want = [s for s in want if s not in finished]
        if skip:
            log(f"resume: {skip} finished, not rerun")
    else:
        again = [s for s in want if s in done]
        if (d / "summary.json").exists() or again:
            print(f"refused: {d} holds finished results ({again or 'summary.json'}); the holdout is never rerun "
                  "(--resume runs only unfinished stages)", file=sys.stderr)
            return 1
    if clear_cache and done:
        print(f"refused: --clear-cache with finished stages {sorted(done)} in {d} would delete the checkpoints they "
              "left (the terminal book endpoints reads); the holdout is never rerun", file=sys.stderr)
        return 1
    processes = (1 if smoke else 4) if processes is None else int(processes)
    run = Run(root, processes, smoke)
    if clear_cache:
        for c in CURRENCIES:
            runner.check_manifest(run.cache(c), clear=True, currency=c)
    do = {"prepare": run.prepare, "frozen": run.frozen, "sensitivity": run.sensitivity, "markouts": run.markouts,
          "endpoints": run.endpoints, "descriptive": run.descriptive, "summary": run.summary}
    log(f"run_holdout {cur}: stages {[s for s in STAGES if s in want]}, {len(run.days)} days "
        f"({run.days[0].date()} .. {run.days[-1].date()}), {processes} processes, smoke={smoke}")
    for s in STAGES:
        if s not in want:
            continue
        t0 = time.perf_counter()
        log(f"stage {s} ...")
        _record(d, s, OUTPUTS[s], do[s]())
        log(f"stage {s} done in {time.perf_counter() - t0:.1f} s")
    return 0


def _cli(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--currency", default="BTC")
    p.add_argument("--stage", "--stages", dest="stages", nargs="+", choices=STAGES)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--out", type=Path)
    p.add_argument("--processes", type=int)
    p.add_argument("--clear-cache", action="store_true")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args(argv)
    return main(a.currency, a.stages, a.smoke, a.out, a.processes, a.clear_cache, a.resume)


if __name__ == "__main__":
    sys.exit(_cli())
