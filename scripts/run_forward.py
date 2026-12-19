"""Forward validation of the fill rule against A's recorded 5-minute books: a sanity check, not a calibration.

Outputs go to ``{out}/forward/BTC/`` (``out`` defaults to the repo's ``results/``); the cache is the forward split's,
``config.cache_dir(out, "forward", CUR)``. Nothing here reads or writes a holdout result, and no forward number
feeds back into one.

**Gate** (``main`` returns 1 and writes nothing): every stage needs B's ``HOLDOUT_UNLOCK``; ``simulate`` and
``validate`` also need ``run_holdout.refusal`` to pass (frozen.json's sha256 equal to PREREGISTRATION.md's line,
sizing.csv the one frozen.json records, the frozen roles), since they run the frozen chosen configuration.

Stages, in this order:

- ``download``: ``download.run_day(CUR, d, $OPTMM_DATA)`` for every day from ``DOWNLOAD_START`` (2026-11-23: the
  lookback of the first forward day) to yesterday (UTC), into B's own A-layout partition ``$OPTMM_DATA`` (default
  ``~/options-mm-data``) -> ``download.json``;
- ``simulate``: with ``VOLSURFACE_DATA=$OPTMM_DATA``, the frozen chosen configuration (design sizing) from
  2026-12-01 to yesterday (the forward split ends there: that day is terminal and closes with its 23:00 fit),
  with probes at every recorded snapshot time from 2026-12-19 -> ``runs/{key}/`` (fills, probes, ...);
- ``validate``: ``books`` checks of those fills and probes against the recorded books, and the mid-vs-ssvi offset
  on the hourly snapshots -> ``validation.csv`` and ``summary.json``.
"""

import argparse
import importlib.util
import json
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import pandas as pd
from volsurface import download

from optmm import books, config, lock, market, runner, select


def _load(name):
    spec = importlib.util.spec_from_file_location(f"_{name}", Path(__file__).resolve().parent / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_holdout = _load("run_holdout")
_design = _holdout._design
log, _write_json = _design.log, _design._write_json

STAGES = ("download", "simulate", "validate")
GATED = ("simulate", "validate")  # run the frozen configuration: the prereg gate applies
CUR = "BTC"
SPLIT = "forward"
DOWNLOAD_START = pd.Timestamp("2026-11-23", tz="UTC")
LABEL = "a sanity check, not a calibration"
HOUR_MS = 3_600_000


def _yesterday() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC").normalize() - pd.Timedelta(days=1)


def _data_root() -> Path:
    return Path(os.environ.get("OPTMM_DATA") or Path.home() / "options-mm-data").expanduser()


@contextmanager
def _store(root: Path):
    """A's store reads ``root`` (the forward partition) inside the block, and whatever it read before after it."""
    old = os.environ.get("VOLSURFACE_DATA")
    os.environ["VOLSURFACE_DATA"] = str(root)
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("VOLSURFACE_DATA", None)
        else:
            os.environ["VOLSURFACE_DATA"] = old


class Run:
    def __init__(self, root, processes: int):
        self.root, self.processes = Path(root), processes
        self.d = self.root / SPLIT / CUR
        self.last = _yesterday()
        self.days = lock.days(SPLIT, last=self.last)
        self.cache = config.cache_dir(self.root, SPLIT, CUR)
        self.data = _data_root()

    def frozen(self):
        """The chosen configuration and its QuoteCfg (design sizing; the cache pinned to it)."""
        fz = json.loads((self.root / "design" / CUR / "frozen.json").read_text())
        cfg = select.parse_key(fz["chosen"])
        csv = self.root / "design" / cfg.currency / "sizing.csv"
        runner.check_manifest(self.cache, sizing=csv, currency=cfg.currency)
        return cfg, _design._qcfg_of(_design.read_sizing(csv))(cfg)

    def books(self) -> pd.DataFrame:
        return books.load_books(CUR, lock.RECORDER_START, lock.split_end(SPLIT, last=self.last), root=books.BOOKS_ROOT)

    # -- stages

    def download(self):
        res = []
        for d in pd.date_range(DOWNLOAD_START, self.last, freq="D"):
            lock.check(d, d + pd.Timedelta(days=1, milliseconds=-1))
            r = download.run_day(CUR, d.date(), self.data) or {}
            res.append({"day": str(d.date()), **r})
            if r.get("failed"):
                log(f"download {d.date()}: failed {[f['task'] for f in r['failed']]}")
        _write_json(self.d / "download.json", {"root": str(self.data), "days": res})
        log(f"download: {len(res)} days into {self.data}")

    def simulate(self):
        cfg, qc = self.frozen()
        probes = sorted(int(t) for t in self.books()["ts"].unique())
        with _store(self.data):
            runner.prepare(CUR, self.days, self.cache, self.processes, SPLIT)
            runner.run_config(cfg, qc, self.days, self.cache, self.d, None, probes=probes)
        log(f"simulate: {cfg.key}, {len(self.days)} days ({self.days[0].date()} .. {self.days[-1].date()}), "
            f"{len(probes)} probe times")

    def validate(self):
        cfg, _ = self.frozen()
        run = self.d / "runs" / cfg.key
        fills = pd.read_parquet(run / "fills.parquet")
        probes = pd.read_parquet(run / "probes.parquet")
        bk = self.books()
        rec = int(lock.RECORDER_START.value // 1_000_000)
        fl = fills[fills["t_ms"] >= rec]
        k_beat, n_beat = books.beat_counts(fl, bk)
        beat = k_beat / n_beat if n_beat else float("nan")
        ins = books.inside(probes, bk)
        sc = books.side_counts(ins)
        rate = books.fill_rate_inside(ins, fl, books.PERIOD_MS)
        missed = books.missed_flow_upper(sc["pooled"]["share"], rate)
        hourly = bk[bk["ts"] % HOUR_MS == 0]
        dms: dict = {}

        def dm_at(t):
            day = pd.Timestamp(int(t), unit="ms", tz="UTC").normalize()
            if day not in dms:
                dms[day] = market.load_day(CUR, day, self.cache, runner._is_terminal(day, self.days))
            return dms[day]

        with _store(self.data):
            mo = books.mid_offset(hourly, lambda t: market.fit_for(dm_at(t), t, strict=True), dm_at)
        rows = [{"metric": "beat_share", "group": "all", "value": beat, "n": n_beat},
                *({"metric": "share_inside", "group": s, "value": sc[s]["share"], "n": sc[s]["n"]}
                  for s in ("bid", "ask", "pooled")),
                {"metric": "missing_side", "group": "probes", "value": sc["missing_side"], "n": sc["probes"]},
                {"metric": "fill_rate_inside", "group": "pooled", "value": rate, "n": sc["pooled"]["inside"]},
                {"metric": "missed_flow_upper", "group": "pooled", "value": missed, "n": sc["pooled"]["n"]},
                *({"metric": "mid_minus_ssvi_vp", "group": r["bucket"], "value": r["mean_vp"], "n": r["n"]}
                  for r in mo.to_dict(orient="records"))]
        pd.DataFrame(rows).to_csv(self.d / "validation.csv", index=False)
        s = {"label": LABEL, "currency": CUR, "key": cfg.key,
             "days": {"first": str(self.days[0].date()), "last": str(self.days[-1].date()), "n": len(self.days)},
             "recorder_start": str(lock.RECORDER_START.date()), "n_snapshots": int(bk["ts"].nunique()),
             "n_fills": int(len(fills)), "n_fills_recorded": int(len(fl)),
             "beat_share": {"value": beat, "n": n_beat}, "inside": sc,
             "fill_rate_inside": {"value": rate, "window_ms": books.PERIOD_MS, "n": sc["pooled"]["inside"]},
             "missed_flow_upper": missed, "mid_offset": mo.to_dict(orient="records"),
             "mid_offset_note": "mid IV - ssvi IV, vol points, hourly snapshots; A's surface sits ~1.3 vp above DVOL",
             "prereg_frozen_sha256": _holdout._sha256(self.root / "design" / CUR / "frozen.json"),
             "code_sha256": config.code_sha256()}
        _write_json(self.d / "summary.json", s)
        log(f"validate: beat {beat:.3f} (n {n_beat}), inside {sc['pooled']['share']:.3f}, fill rate {rate:.3f}, "
            f"missed <= {missed:.3f}")


def main(currency="BTC", stages=None, out=None, clear_cache=False, processes=None) -> int:
    cur = currency.upper()
    want = list(STAGES) if stages is None else list(stages)
    unknown = [s for s in want if s not in STAGES]
    if unknown:
        print(f"unknown stages {unknown}; stages are {' '.join(STAGES)}", file=sys.stderr)
        return 2
    if cur != CUR:
        print(f"the forward check runs BTC's frozen chosen configuration (--currency {CUR})", file=sys.stderr)
        return 2
    root = Path(lock.REPO_ROOT) / "results" if out is None else Path(out)
    why = None if lock.is_unlocked() else f"the forward split is locked: no {lock.UNLOCK_FILE} at {lock.REPO_ROOT}"
    if why is None and any(s in GATED for s in want):
        why = _holdout.refusal(CUR, root)
    if why:
        print(f"refused: {why}", file=sys.stderr)
        return 1
    run = Run(root, 4 if processes is None else int(processes))
    if clear_cache:
        runner.check_manifest(run.cache, clear=True, currency=CUR)
    do = {"download": run.download, "simulate": run.simulate, "validate": run.validate}
    log(f"run_forward {cur}: stages {[s for s in STAGES if s in want]}, forward days {run.days[0].date()} .. "
        f"{run.days[-1].date()}, data {run.data}")
    for s in STAGES:
        if s in want:
            t0 = time.perf_counter()
            do[s]()
            log(f"stage {s} done in {time.perf_counter() - t0:.1f} s")
    return 0


def _cli(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--currency", default="BTC")
    p.add_argument("--stage", "--stages", dest="stages", nargs="+", choices=STAGES)
    p.add_argument("--out", type=Path)
    p.add_argument("--clear-cache", action="store_true")
    p.add_argument("--processes", type=int)
    a = p.parse_args(argv)
    return main(a.currency, a.stages, a.out, a.clear_cache, a.processes)


if __name__ == "__main__":
    sys.exit(_cli())
