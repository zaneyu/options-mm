"""The whole design pipeline, then the pre-registration tables, with both holdout locks on: no read reaches
2025-12-01."""

import importlib.util
import json
from pathlib import Path

import pandas as pd
from volsurface import periods, store

import synth

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
STAGES = ["prepare", "flow", "sizing", "grid", "select", "frozen", "attribution"]  # markouts: > 4 min on synth


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_full_design_pipeline_locked(b_locked, a_locked, store_root, monkeypatch, tmp_path):
    # store loaders also raise on any date >= 2025-12-01; synthetic store 2025-11-27..30
    synth.write_store(store_root, "BTC", "2025-11-27", "2025-11-30")
    reads = []
    read, insts = store._read, store.candle_instruments

    def guard(start, end):
        s, e = store._utc(start), store._utc(end)
        reads.append((s, e))
        if s >= periods.HOLDOUT_START or e >= periods.HOLDOUT_START:
            raise periods.HoldoutLocked(f"store read {s} -> {e} reaches the holdout")

    def _read(subdir, start, end, outcome_end=None, root=None):
        guard(start, end if outcome_end is None else max(store._utc(end), store._utc(outcome_end)))
        return read(subdir, start, end, outcome_end, root)

    def candle_instruments(currency, day):
        d = store._utc(day).normalize()
        guard(d, d + pd.Timedelta(days=1) - pd.Timedelta(seconds=1))
        return insts(currency, day)

    monkeypatch.setattr(store, "_read", _read)
    monkeypatch.setattr(store, "candle_instruments", candle_instruments)
    run_design, prereg_tables = _load_script("run_design"), _load_script("prereg_tables")
    out = tmp_path / "results"
    assert run_design.main("BTC", stages=STAGES, smoke=True, days=("2025-11-28", "2025-11-30"), out=out,
                           processes=1) == 0
    assert reads and max(e for _, e in reads) < periods.HOLDOUT_START
    n_reads = len(reads)
    assert prereg_tables.main("BTC", out=out) == 0
    assert len(reads) == n_reads  # the tables read design outputs only, never the store
    d = out / "design" / "BTC"
    g = pd.read_parquet(d / "grid_daily.parquet")  # one row per configuration per simulated day, fills or not
    assert g.groupby("key")["day"].nunique().eq(3).all() and len(g) == 4 * 3 and g["pnl"].notna().all()
    for f in ("power.csv", "coverage.csv", "size.csv", "delta.csv"):
        assert (d / f).exists()
    fz = json.loads((d / "frozen.json").read_text())
    assert fz["inference"]["method"] in ("hac", "weekly") and "q3_diff" in fz["inference"]["mde"]
    assert set(pd.read_csv(d / "power.csv")["endpoint"]) >= {"q1_pnl", "q2_diff", "q3_diff"}
