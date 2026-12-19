"""The holdout runner: the unlock and prereg gate, the never-rerun rule, the endpoint rules and a smoke run on a
synthetic holdout store."""

import hashlib
import importlib.util
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pytest import approx
from volsurface import periods, store

import synth
from optmm import config, lock, runner, sim
from optmm.infer import decide_q1, hac_ci, hac_lower, mde, q3
from synth import ts

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
RNG = np.random.default_rng(13)


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


run_holdout = _load_script("run_holdout")
run_design = _load_script("run_design")

CHOSEN = sim.SimCfg("ssvi", 2.0, 1.0, 1.0)
FROZEN = {"chosen": CHOSEN.key, "other_source": sim.SimCfg("mark", 2.0, 1.0, 1.0).key,
          "kappa0": sim.SimCfg("ssvi", 2.0, 0.0, 1.0).key, "kappa_alt": CHOSEN.key}
INFERENCE = {"method": "hac", "delta": 1.0, "delta_q3": 1.0, "crit_size_corrected": 1.9, "crit_nominal": 1.645,
             "mde": {"q1_pnl": 2.0, "q2_diff": 3.0, "q3_diff": 2.0, "sec_spread": 1.0, "sec_carry": 2.0}}
SIZING = {"V_ref": (1e9, 1e9, 1e9), "G_ref": 1e12, "med_vega": (1.0, 1.0, 1.0), "med_gamma": 1.0, "med_size": 1.0,
          "Q": 1.0, "pos_lim": 10.0, "n_days": 3, "n_orders": 100}


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write_design_outputs(root, frozen, prereg_sha=None):
    """``{root}/design/BTC/frozen.json`` and ``sizing.csv``, ``{root}/design/ETH/sizing.csv`` (pinned in frozen.json
    as prereg_tables does), and
    ``{lock.REPO_ROOT}/PREREGISTRATION.md`` with the line ``frozen.json sha256: <hex>`` (the real sha unless
    ``prereg_sha`` is given)."""
    d = Path(root) / "design" / "BTC"
    run_design.write_sizing(d / "sizing.csv", {**SIZING, "Q": 1.0})
    eth = Path(root) / "design" / "ETH" / "sizing.csv"
    run_design.write_sizing(eth, {**SIZING, "Q": 10.0, "pos_lim": 100.0})
    fz = {**frozen, "sizing_sha256": _sha(d / "sizing.csv"), "eth_sizing_sha256": _sha(eth), "currency": "BTC"}
    run_design._write_json(d / "frozen.json", fz)
    sha = _sha(d / "frozen.json") if prereg_sha is None else prereg_sha
    (Path(lock.REPO_ROOT) / "PREREGISTRATION.md").write_text(
        "# Pre-registration\n\nThe frozen set:\n\n" f"frozen.json sha256: {sha}\n\nMore text.\n")
    return d


# ---------------------------------------------------------------- the brief's tests

def test_refuses_without_unlock(b_locked, tmp_path):
    assert run_holdout.main("BTC", out=tmp_path) == 1 and not (tmp_path / "holdout").exists()


def test_refuses_changed_frozen(b_unlocked, tmp_path):
    write_design_outputs(tmp_path, frozen={"chosen": "x"}, prereg_sha="deadbeef")
    assert run_holdout.main("BTC", out=tmp_path) == 1 and not (tmp_path / "holdout").exists()


def test_endpoints_planted():  # known series -> Q1 "edge exists", Q2 CI excludes 0, Q3 per rule
    x, y = RNG.normal(1, 1, 365), RNG.normal(0, 1, 365)
    lo, hi = hac_ci(x - y)
    assert decide_q1(hac_lower(x), mde(x, 365, "hac"), 0.1) == "edge exists" and lo > 0
    assert q3(0.5 * x, x, 1.0, 0.5, "hac")["verdict"] == "skew helps"


def test_edges(b_unlocked):  # first day flat: test_split_start_flat (T10); liquidation sign: test_liquidation_adj_negative (T7)
    assert lock.split_end("holdout") == ts("2026-11-30 23:59:59") and lock.days("holdout")[0] == ts("2025-12-01")
    assert len(lock.days("holdout")) == 365


# ---------------------------------------------------------------- the gate

def test_prereg_sha_line(b_unlocked, tmp_path):
    d = write_design_outputs(tmp_path, {**FROZEN, "inference": INFERENCE})
    assert run_holdout.prereg_sha(tmp_path) == _sha(d / "frozen.json")
    assert run_holdout.refusal("BTC", tmp_path) is None  # unlocked, sha matches, sizing matches
    p = tmp_path / "PREREGISTRATION.md"
    p.write_text(p.read_text() + "frozen.json sha256: " + "0" * 64 + "\n")  # two different lines: ambiguous
    assert run_holdout.prereg_sha(tmp_path) is None and run_holdout.refusal("BTC", tmp_path)
    p.write_text("no sha line\n")
    assert run_holdout.prereg_sha(tmp_path) is None and run_holdout.main("BTC", out=tmp_path) == 1


def test_refuses_valid_but_wrong_sha(b_unlocked, tmp_path):
    write_design_outputs(tmp_path, FROZEN, prereg_sha="ab" * 32)
    assert run_holdout.main("BTC", out=tmp_path) == 1 and not (tmp_path / "holdout").exists()


def test_refuses_changed_sizing(b_unlocked, tmp_path):
    d = write_design_outputs(tmp_path, FROZEN)
    run_design.write_sizing(d / "sizing.csv", {**SIZING, "G_ref": 2e12})  # frozen.json's sizing_sha256 now stale
    assert run_holdout.main("BTC", out=tmp_path) == 1 and not (tmp_path / "holdout").exists()


@pytest.mark.parametrize("change", ["missing", "edited"])
def test_refuses_eth_sizing_not_pinned(b_unlocked, tmp_path, change):
    write_design_outputs(tmp_path, {**FROZEN, "inference": INFERENCE})
    eth = tmp_path / "design" / "ETH" / "sizing.csv"
    if change == "missing":
        eth.unlink()
    else:
        run_design.write_sizing(eth, {**SIZING, "Q": 10.0, "pos_lim": 50.0})
    assert run_holdout.refusal("BTC", tmp_path) and run_holdout.main("BTC", out=tmp_path) == 1
    assert not (tmp_path / "holdout").exists()


def _nothing_written(root):
    return not (root / "holdout_smoke").exists() and not (root / "holdout").exists() and not (root / "cache").exists()


def test_smoke_refused_on_real_store(b_unlocked, tmp_path, monkeypatch):
    """--smoke writes nothing to the ledger, so on real data it would be a peek: it runs only with the test-only
    OPTMM_SYNTHETIC_STORE=1 and a VOLSURFACE_DATA that is not a real store."""
    out = tmp_path / "results"
    write_design_outputs(out, {**FROZEN, "inference": INFERENCE})
    syn = tmp_path / "synthetic"
    syn.mkdir()
    monkeypatch.delenv("OPTMM_DATA", raising=False)
    monkeypatch.setenv("VOLSURFACE_DATA", str(syn))
    monkeypatch.delenv(run_holdout.SMOKE_ENV, raising=False)
    assert run_holdout.smoke_refusal() and run_holdout.main("BTC", smoke=True, out=out) == 1  # no test flag
    monkeypatch.setenv(run_holdout.SMOKE_ENV, "1")
    assert run_holdout.smoke_refusal() is None
    monkeypatch.delenv("VOLSURFACE_DATA")  # unset: A's default store, real data
    assert run_holdout.main("BTC", smoke=True, out=out) == 1
    real = [str(Path.home() / "vol-surface-data"), "~/vol-surface-data", str(Path.home() / "options-mm-data"),
            str(Path(periods.REPO_ROOT) / "data")]
    for r in real:
        monkeypatch.setenv("VOLSURFACE_DATA", r)
        assert run_holdout.smoke_refusal() and run_holdout.main("BTC", smoke=True, out=out) == 1, r
    monkeypatch.setenv("OPTMM_DATA", str(syn))  # the forward partition is real data too
    monkeypatch.setenv("VOLSURFACE_DATA", str(syn))
    assert run_holdout.main("BTC", smoke=True, out=out) == 1
    assert _nothing_written(out)


def test_refuses_without_inference(b_unlocked, tmp_path):  # prereg_tables has not run: no pre-registered rules
    write_design_outputs(tmp_path, FROZEN)
    assert run_holdout.main("BTC", out=tmp_path) == 1 and not (tmp_path / "holdout").exists()


def test_eth_is_a_sensitivity_row_only(b_unlocked, tmp_path):
    assert run_holdout.main("ETH", out=tmp_path) == 2 and not (tmp_path / "holdout").exists()


# ---------------------------------------------------------------- never rerun

def test_never_rerun(b_unlocked, tmp_path):
    write_design_outputs(tmp_path, {**FROZEN, "inference": INFERENCE})
    h = tmp_path / "holdout" / "BTC"
    h.mkdir(parents=True)
    (h / "summary.json").write_text('{"q1": "edge exists"}\n')
    (h / "endpoints.json").write_text('{"x": 1}\n')
    snap = {p.name: p.read_bytes() for p in h.iterdir()}
    assert run_holdout.main("BTC", out=tmp_path) == 1  # a finished run is never overwritten
    assert run_holdout.main("BTC", stages=["endpoints"], out=tmp_path) == 1
    assert {p.name: p.read_bytes() for p in h.iterdir()} == snap
    # --resume skips finished stages and checks they are unchanged
    run_holdout._record(h, "endpoints", ["endpoints.json"])
    run_holdout._record(h, "summary", ["summary.json"])
    progress = (h / run_holdout.PROGRESS).read_bytes()
    assert run_holdout.main("BTC", stages=["endpoints", "summary"], out=tmp_path, resume=True) == 0
    assert (h / "summary.json").read_bytes() == snap["summary.json"] and (h / run_holdout.PROGRESS).read_bytes() == progress
    p = json.loads((h / run_holdout.PROGRESS).read_text())  # finished under other code: refuse to resume
    for k in ("code_sha256", "script_sha256"):
        q = json.loads(json.dumps(p))
        q["endpoints"][k] = "0" * 64
        (h / run_holdout.PROGRESS).write_text(json.dumps(q))
        assert run_holdout.main("BTC", stages=["endpoints", "summary"], out=tmp_path, resume=True) == 1, k
    (h / run_holdout.PROGRESS).write_bytes(progress)
    (h / "endpoints.json").write_text('{"x": 2}\n')  # a finished output changed: refuse even with --resume
    assert run_holdout.main("BTC", stages=["endpoints", "summary"], out=tmp_path, resume=True) == 1
    # an unfinished run (no summary) cannot rerun a finished stage without --resume either
    (h / "summary.json").unlink()
    (h / "endpoints.json").write_text('{"x": 1}\n')
    assert run_holdout.main("BTC", stages=["endpoints"], out=tmp_path) == 1


# ---------------------------------------------------------------- series and planted endpoints

def _daily(key, days, pnl, **cols):
    n = len(days)
    d = {"key": key, "day": pd.DatetimeIndex(days), "pnl": np.asarray(pnl, float), "n_fills": np.ones(n, int)}
    for c in ("edge_ref", "fee_option", "fee_hedge", "slip_hedge", "basis", "theta", "gamma"):
        d[c] = np.asarray(cols.get(c, np.zeros(n)), float)
    return pd.DataFrame(d)


def test_series_on_full_calendar():
    days = [ts("2025-12-03"), ts("2025-12-04"), ts("2026-11-30")]
    x = run_holdout.series(_daily("k", days, [1.0, 2.0, 3.0]), "k")
    assert len(x) == 365 and np.isnan(x[:2]).all() and x[2] == 1.0 and x[3] == 2.0 and x[-1] == 3.0
    assert np.isfinite(x).sum() == 3
    with pytest.raises(ValueError):  # a design day is not a holdout day
        run_holdout.series(_daily("k", [ts("2025-11-30")], [1.0]), "k")


def test_endpoints_from_daily():
    cal = run_holdout.CAL
    x0 = RNG.normal(0, 10, 365)
    chosen = 0.5 * x0 + 5.0 + RNG.normal(0, 0.1, 365)  # ssvi kappa 1: higher mean, half the sd
    mark = RNG.normal(0, 1, 365)
    edge = RNG.normal(2, 1, 365)
    daily = pd.concat([_daily(FROZEN["chosen"], cal, chosen, edge_ref=edge, fee_option=np.full(365, 0.5)),
                       _daily(FROZEN["other_source"], cal, mark), _daily(FROZEN["kappa0"], cal, x0)])
    e = run_holdout.endpoints(daily, {**FROZEN, "inference": INFERENCE}, liquidation=-3.0)
    q1 = e["q1"]
    assert q1["verdict"] == "edge exists" and q1["lower"] == approx(hac_lower(chosen)) and q1["n"] == 365
    assert q1["lower_size_corrected"] == approx(hac_lower(chosen, crit=1.9))
    sp = e["secondary"]["sec_spread"]
    assert sp["mean"] == approx((edge - 0.5).mean()) and (sp["ci_lo"], sp["ci_hi"]) == approx(hac_ci(edge - 0.5))
    q2 = e["q2"]  # ssvi - mark, whichever is chosen
    assert q2["ssvi"] == FROZEN["chosen"] and q2["mean"] == approx((chosen - mark).mean()) and q2["claim"]
    assert e["q3"]["verdict"] == "skew helps" and e["q3"]["kappa_alt"] == FROZEN["chosen"]
    liq = e["q1_liquidation"]
    assert liq["adj"] == -3.0 and liq["sum"] == approx(chosen.sum() - 3.0) and liq["mean"] == approx(chosen.mean() - 3 / 365)
    # a non-finite Q1 input: "not computable" under smoke only; the real run raises
    nan_inf = {**FROZEN, "inference": {**INFERENCE, "mde": {**INFERENCE["mde"], "q1_pnl": float("nan")}}}
    assert run_holdout.endpoints(daily, nan_inf, 0.0, smoke=True)["q1"]["verdict"] == "not computable"
    with pytest.raises(ValueError):
        run_holdout.endpoints(daily, nan_inf, 0.0)
    # mark chosen: Q2 is still ssvi - mark
    fz2 = {**FROZEN, "chosen": FROZEN["other_source"], "other_source": FROZEN["chosen"], "inference": INFERENCE}
    assert run_holdout.endpoints(daily, fz2, 0.0)["q2"]["mean"] == approx((chosen - mark).mean())


def test_markout_means_not_sampled_sums():  # theta/vol over the sampled fills only; delta over every finite fill
    n = 4
    t = ts("2026-03-02").value // 1_000_000 + np.arange(n) * 3_600_000
    f = synth.fills_df(t_ms=t, our_side=[1, -1, 1, -1], qty=[1.0] * n, price=[0.010] * n)
    f["k"], f["bucket"], f["taker_total"], f["S"] = 0.0, 1, np.arange(1.0, n + 1), 100_000.0
    f["fair_own"], f["fair_mark"], f["edge_ref"] = 0.011, 0.012, [4.0, 2.0, 0.0, 2.0]
    f["mo_d1"] = [1.0, 3.0, np.nan, 5.0]
    f["lo_sampled"] = [True, False, True, False]
    f["mo_th1"] = [2.0, np.nan, 6.0, np.nan]
    row = run_holdout.markout_row(f)
    assert row["n_lo"] == 2 and row["mo_th1_n"] == 2 and row["mo_th1_mean"] == 4.0 and row["mo_d1_mean"] == 3.0
    assert row["edge_ref_per_fill"] == 2.0 and np.isnan(row["mo_vol2_mean"]) and row["mo_vol2_n"] == 0
    bb = run_holdout.by_bucket_means(f).set_index(["by", "level"])
    r = bb.loc[("tenor", "(7,30]")]
    assert r["n"] == 4 and r["n_lo"] == 2 and r["mo_th1_n"] == 2 and r["mo_th1_mean"] == 4.0
    assert r["mo_d1_n"] == 3 and r["mo_d1_mean"] == 3.0 and r["edge_ref"] == 8.0 and r["edge_ref_per_fill"] == 2.0
    assert not any(c in bb.columns for c in run_holdout.markouts.COLS)


# ---------------------------------------------------------------- a smoke run on a synthetic holdout store

def test_smoke_run(b_unlocked, store_root, monkeypatch, tmp_path):
    for cur in ("BTC", "ETH"):
        synth.write_store(store_root, cur, "2026-11-27", "2026-11-30")
    reads = []
    read = store._read

    def _read(subdir, start, end, outcome_end=None, root=None):
        reads.append(max(store._utc(end), store._utc(outcome_end or end)))
        return read(subdir, start, end, outcome_end, root)

    monkeypatch.setattr(store, "_read", _read)
    out = tmp_path / "results"
    write_design_outputs(out, {**FROZEN, "inference": INFERENCE})
    design = {p: p.read_bytes() for p in (out / "design").rglob("*") if p.is_file()}
    assert run_holdout.main("BTC", smoke=True, out=out, processes=1) == 0
    assert reads and max(reads) <= lock.HOLDOUT_END  # nothing past the holdout's last instant
    assert {p: p.read_bytes() for p in (out / "design").rglob("*") if p.is_file()} == design
    h = out / "holdout_smoke" / "BTC"
    assert not (out / "holdout").exists()  # smoke never touches the real holdout outputs
    fd = pd.read_parquet(h / "frozen_daily.parquet")  # three distinct runs: kappa_alt aliases chosen
    assert set(fd["key"]) == set(FROZEN.values()) and len(fd) == 3 * 2 and fd["pnl"].notna().all()
    sd = pd.read_parquet(h / "sensitivity_daily.parquet")
    assert set(sd["row"]) == set(run_holdout.SENSITIVITY) and len(sd) == 7 * 2
    assert sd.loc[sd["row"] == "eth", "key"].iloc[0].startswith("ETH_")
    e = json.loads((h / "endpoints.json").read_text())
    assert e["q1"]["verdict"] in ("edge exists", "no evidence", "underpowered") and e["q1"]["n"] == 2
    assert e["q1"]["sum"] == approx(fd.loc[fd["key"] == FROZEN["chosen"], "pnl"].sum())
    # the liquidation row is the chosen run's terminal book at its last mark, crossing h
    qc = run_design._qcfg_of(SIZING)(CHOSEN)
    ck = config.cache_dir(out, "holdout_smoke", "BTC") / "runs" / runner.sizing_sha(qc)[:8] / CHOSEN.key
    acct = pickle.loads((ck / "2026-11-30.pkl").read_bytes())["state"].acct
    adj = e["q1_liquidation"]["adj"]
    assert adj == approx(acct.liquidation_adj(acct.mk, CHOSEN.h)) and adj <= 0
    mo = pd.read_csv(h / "markouts.csv")
    assert set(mo["key"]) == set(FROZEN.values()) and (mo["n_lo"] <= mo["n_fills"]).all()
    bb = pd.read_csv(h / "by_bucket.csv")
    assert "mo_th1_mean" in bb.columns and "mo_th1" not in bb.columns  # sampled markouts as per-fill means only
    sens = pd.read_csv(h / "sensitivity.csv")
    assert set(sens["row"]) == {"chosen", *run_holdout.SENSITIVITY}
    s = json.loads((h / "summary.json").read_text())
    assert s["smoke"] and s["endpoints"]["q1"]["verdict"] == e["q1"]["verdict"] and s["days"]["n"] == 2
    assert s["prereg_frozen_sha256"] == _sha(out / "design" / "BTC" / "frozen.json")
    before = {p.name: p.read_bytes() for p in h.iterdir() if p.is_file()}
    assert run_holdout.main("BTC", smoke=True, out=out, processes=1) == 1  # never rerun
    assert run_holdout.main("BTC", smoke=True, out=out, processes=1, resume=True) == 0  # all finished: nothing runs
    assert {p.name: p.read_bytes() for p in h.iterdir() if p.is_file()} == before
