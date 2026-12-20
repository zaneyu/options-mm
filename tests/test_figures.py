"""make_figures on planted holdout outputs written with run_holdout's own writers' schema; results only, no store."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from volsurface import store

from optmm import attrib

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


KEY = "chosen-key"


def _plant(root: Path) -> Path:
    rh = _load("run_holdout")
    rng = np.random.default_rng(0)
    hold = root / "holdout" / "BTC"
    (root / "design" / "BTC").mkdir(parents=True)
    hold.mkdir(parents=True)
    days = pd.date_range("2025-12-01", periods=10, freq="D", tz="UTC")
    daily = pd.DataFrame({c: rng.normal(size=10) for c in attrib.DAILY_COLS if c != "day"})
    daily["day"] = days
    daily["key"], daily["roles"] = KEY, "chosen"
    other = daily.assign(key="other")
    pd.concat([daily, other]).to_parquet(hold / "frozen_daily.parquet")
    (hold / "summary.json").write_text(json.dumps({"frozen": {"chosen": KEY}}))
    sz = {f"V_ref_b{b}": 2.0 for b in range(3)} | {"G_ref": 1.0}
    pd.DataFrame(list(sz.items()), columns=["name", "value"]).to_csv(root / "design" / "BTC" / "sizing.csv", index=False)
    n = 400
    f = pd.DataFrame({"t_ms": rng.integers(0, 86_400_000 * 5, n), "our_side": rng.choice([-1, 1], n),
                      "qty": rng.uniform(0.1, 2, n), "edge_ref": rng.normal(size=n), "S": 90_000.0,
                      "price": rng.uniform(0.01, 0.1, n), "fair_own": rng.uniform(0.01, 0.1, n),
                      "fair_mark": rng.uniform(0.01, 0.1, n), "k": rng.uniform(-0.4, 0.4, n),
                      "bucket": rng.integers(0, 3, n), "taker_total": rng.uniform(1, 10, n),
                      "lo_sampled": rng.random(n) < 0.05})
    for c in rh.markouts.COLS:
        f[c] = rng.normal(size=n)
        if "th" in c or "vol" in c:
            f.loc[~f["lo_sampled"], c] = np.nan
    f.loc[f["lo_sampled"].to_numpy().nonzero()[0][:3], ["mo_vol1", "mo_vol2"]] = np.nan  # leave-out fits failed
    rh.by_bucket_means(f).to_csv(hold / "by_bucket.csv", index=False)
    return hold


def test_make_figures_smoke(tmp_path, monkeypatch):
    def no_store(*a, **k):
        raise AssertionError("make_figures read the store")

    monkeypatch.setattr(store, "_read", no_store)
    hold = _plant(tmp_path)
    mf = _load("make_figures")
    out = mf.main(hold, tmp_path / "figs")
    assert [p.name for p in out] == ["cum_pnl_attribution.png", "markout_curve.png", "edge_vs_adverse.png",
                                     "inventory_vega.png"]
    for p in out:
        assert p.is_file() and p.stat().st_size > 1000
        assert p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert [p.read_bytes() for p in mf.main(hold, tmp_path / "figs2")] == [p.read_bytes() for p in out]


def test_figures_refuse_mixed_populations_and_missing_sizing(tmp_path):
    """H1/H2 add theta and vol means: they must be over the same fills. The V_ref lines need sizing.csv."""
    hold = _plant(tmp_path)
    mf = _load("make_figures")
    b = pd.read_csv(hold / "by_bucket.csv")
    assert (b["mo_th1_n"] == b["mo_vol1_n"]).all() and (b["mo_th2_n"] == b["mo_vol2_n"]).all()
    b.loc[b["by"] == "tenor", "mo_vol1_n"] += 1
    b.to_csv(hold / "by_bucket.csv", index=False)
    with pytest.raises(ValueError, match="same fills"):
        mf.markout_curve(hold, tmp_path)
    (tmp_path / "design" / "BTC" / "sizing.csv").unlink()
    with pytest.raises(FileNotFoundError):
        mf.inventory_vega(hold, tmp_path)
