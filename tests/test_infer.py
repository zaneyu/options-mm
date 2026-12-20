"""Inference helpers (HAC and weekly bounds, MDE, coverage, size, Q1-Q3 rules) and the pre-registration tables."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pytest import approx
from scipy import stats as sps
from volsurface import stats

from optmm import config
from optmm.infer import (coverage, decide_q1, hac_ci, hac_lower, mde, q2, q3, size_check, stationary_indices, weekly,
                         weekly_lower)

RNG = np.random.default_rng(0)
SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _ar1(n, phi, seed):
    r = np.random.default_rng(seed)
    e = r.normal(size=n)
    z = np.empty(n)
    z[0] = e[0]
    for t in range(1, n):
        z[t] = phi * z[t - 1] + e[t]
    return z


x = _ar1(365, 0.4, 1) + 0.3


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- bounds and MDE

def test_hac_lower_iid():
    x = RNG.normal(1, 1, 10000)
    assert x.mean() - hac_lower(x) == approx(1.645 * x.std(ddof=1) / 100, rel=0.05)  # the margin, not the bound


def test_hac_lower_matches_hac_t_and_crit():
    se = x.mean() / stats.hac_t(x, lags=5)
    assert hac_lower(x) == approx(x.mean() - sps.norm.ppf(0.95) * se)
    assert hac_lower(x, crit=2.0) == approx(x.mean() - 2.0 * se)
    lo, hi = hac_ci(x)
    assert (lo + hi) / 2 == approx(x.mean()) and hi - lo == approx(2 * 1.959964 * se, rel=1e-6)


def test_mde_5_lags():
    assert mde(x, 365, "hac") == approx(2.4865 * np.sqrt(stats._lrv(x, 5) / 365), rel=1e-4)


def test_weekly_means_from_first_day():
    d = np.arange(17, dtype=float)
    d[8] = np.nan
    w = weekly(d)  # two weeks, the 3-day tail folded into the last; NaN days left out of their week
    assert w.tolist() == approx([3.0, (7 + sum(range(9, 17))) / 9])
    assert weekly(np.arange(365.0))[-1] == approx(np.arange(357.0, 365.0).mean())  # 365 = 52 x 7 + 1: an 8-day week
    assert len(weekly(np.arange(365.0))) == 52 and len(weekly(np.arange(6.0))) == 0
    assert np.isnan(weekly_lower(d[:7]))  # one week: no t bound
    lead = np.r_[np.full(7, np.nan), d[:14]]  # an all-NaN leading week (a sim that starts late) is dropped
    assert weekly(lead).tolist() == approx(weekly(d[:14]).tolist())


def test_weekly_lower_and_mde():
    y = RNG.normal(0.5, 2, 364)
    w = y.reshape(52, 7).mean(axis=1)
    assert weekly_lower(y) == approx(w.mean() - sps.t.ppf(0.95, 51) * w.std(ddof=1) / np.sqrt(52))
    assert weekly_lower(y, crit=2.3) == approx(w.mean() - 2.3 * w.std(ddof=1) / np.sqrt(52))  # size-corrected
    assert mde(y, 365, "weekly") == approx((sps.t.ppf(0.95, 51) + sps.t.ppf(0.8, 51)) * w.std(ddof=1) / np.sqrt(52))


# ---------------------------------------------------------------- bootstrap, coverage, size

def test_stationary_indices_blocks():
    idx = stationary_indices(100, 5, 400, np.random.default_rng(3))
    assert idx.shape == (400, 100) and idx.min() >= 0 and idx.max() < 100
    cont = (np.diff(idx, axis=1) % 100 == 1).mean()  # a block continues with prob 1 - 1/5 (plus chance restarts)
    assert cont == approx(0.8 + 0.2 / 100, abs=0.01)
    assert stationary_indices(100, 5, 3, np.random.default_rng(3), m=365).shape == (3, 365)


def test_coverage_iid():
    assert abs(coverage(np.random.default_rng(21).normal(size=365)) - 0.95) < 0.02


def test_coverage_undercovers_on_long_memory():  # AR(0.9): 5 lags understate the LRV
    assert coverage(_ar1(365, 0.9, 2), n_sims=500) < 0.9


def test_size_check_skewed():
    assert size_check(-np.random.default_rng(22).lognormal(0, 1.5, 365))["crit"] > 1.645  # left-skewed x -> heavy upper t tail


def test_size_check_normal():
    r = np.random.default_rng(23)
    s = size_check(r.normal(size=365))
    assert s["crit"] == approx(1.645, abs=0.12) and s["fpr"] == approx(0.05, abs=0.02)
    w = size_check(r.normal(size=365), method="weekly")
    assert w["crit_nominal"] == approx(sps.t.ppf(0.95, 51)) and w["crit"] == approx(w["crit_nominal"], abs=0.15)


# ---------------------------------------------------------------- decision rules

@pytest.mark.parametrize("a,v", [((0.1, 1, 1), "edge exists"), ((-0.1, 0.5, 1), "no evidence"),
                                 ((-0.1, 2, 1), "underpowered"), ((0.1, 1, 0), "undetermined")])
def test_decide_q1(a, v):
    assert decide_q1(*a) == v


def test_decide_q1_nonfinite():
    with pytest.raises(ValueError):
        decide_q1(np.nan, 1, 1)


def test_q2_two_sided():
    d = RNG.normal(1, 1, 365)
    r = q2(d)
    assert r["lo"] < r["mean"] < r["hi"] and r["claim"]
    assert (r["lo"], r["hi"]) == approx(hac_ci(d)) and r["t"] == approx(stats.hac_t(d, lags=5))
    z = d - d.mean()  # mean exactly 0: the CI straddles 0, no claim
    assert not q2(z)["claim"]


def test_q3_rules():
    x0 = RNG.normal(0, 10, 365)
    xa = 0.5 * x0 + RNG.normal(0, 0.1, 365)
    assert q3(xa, x0, 1.0, 0.5, "hac")["verdict"] == "skew helps"
    assert q3(x0, x0, 1.0, 0.5, "hac")["verdict"] == "no evidence"
    assert q3(x0, x0, 1.0, 2.0, "hac")["verdict"] == "underpowered"


def test_q3_mean_cost_blocks_skew_helps():  # lower SD but a mean loss well past -delta
    x0 = RNG.normal(0, 10, 365)
    xa = 0.5 * x0 - 5.0
    r = q3(xa, x0, 1.0, 0.5, "hac")
    assert r["sd_ratio_hi"] < 1 and r["lower"] < -1.0 and r["verdict"] == "no evidence"


def test_joint_bootstrap_pairs_days():  # identical series resampled on the same days -> SD ratio is 1 in every draw
    x = RNG.normal(0, 1, 365)
    assert q3(x, x, 1.0, 0.5, "hac")["sd_ratio_hi"] == approx(1.0)


# ---------------------------------------------------------------- prereg_tables on a planted design directory

KEYS = {"chosen": "BTC_ssvi_h2_k1_b1_L1_q0.5_ct_c0", "other_source": "BTC_mark_h2_k1_b1_L1_q0.5_ct_c0",
        "kappa0": "BTC_ssvi_h2_k0_b1_L1_q0.5_ct_c0", "kappa_alt": "BTC_ssvi_h2_k1_b1_L1_q0.5_ct_c0"}


@pytest.fixture
def planted_design(tmp_path):
    days = pd.date_range("2024-12-01", periods=120, freq="D", tz="UTC")
    rows = []
    for i, key in enumerate(dict.fromkeys(KEYS.values())):
        r = np.random.default_rng(10 + i)
        rows.append(pd.DataFrame({"day": days, "pnl": r.normal(5, 20, len(days)),
                                  "edge_ref": r.normal(2, 10, len(days)), "fee_option": r.uniform(0, 1, len(days)),
                                  "fee_hedge": 0.1, "slip_hedge": 0.2, "basis": 0.0, "theta": 1.0, "gamma": -1.5,
                                  "n_fills": 3, "key": key}))
    d = tmp_path / "design" / "BTC"
    d.mkdir(parents=True)
    pd.concat(rows, ignore_index=True).to_parquet(d / "grid_daily.parquet", index=False)
    (d / "frozen.json").write_text(json.dumps({**KEYS, "currency": "BTC"}))
    man = config.cache_dir(tmp_path, "design", "BTC") / "manifest.json"
    man.parent.mkdir(parents=True)
    man.write_text(json.dumps(DESIGN_MANIFEST))
    return tmp_path, d, pd.concat(rows, ignore_index=True)


DESIGN_MANIFEST = {"code_sha256": "c0de" * 16, "frozen_cfg": "FrozenCfg(...)", "currency": "BTC"}


def test_prereg_tables_pins_the_design_code(planted_design):
    """frozen.json carries the design cache's code hash, which the holdout gate requires of the current code."""
    out, d, _ = planted_design
    assert _load_script("prereg_tables").main("BTC", out=out) == 0
    fz = json.loads((d / "frozen.json").read_text())
    assert fz["design_code_sha256"] == "c0de" * 16 and fz["design_frozen_cfg"] == "FrozenCfg(...)"
    (config.cache_dir(out, "design", "BTC") / "manifest.json").unlink()  # no design cache: nothing to pin
    assert _load_script("prereg_tables").main("BTC", out=out) == 2


def test_prereg_tables_values(planted_design):
    out, d, daily = planted_design
    pt = _load_script("prereg_tables")
    assert pt.main("BTC", out=out) == 0
    ch = daily[daily["key"] == KEYS["chosen"]].sort_values("day")
    dl = pd.read_csv(d / "delta.csv").iloc[0]
    assert dl["delta"] == approx(0.10 * ch["edge_ref"].abs().mean()) and dl["key"] == KEYS["chosen"]
    fz = json.loads((d / "frozen.json").read_text())
    inf = fz["inference"]
    assert inf["method"] in ("hac", "weekly") and fz["chosen"] == KEYS["chosen"]
    cov = pd.read_csv(d / "coverage.csv").set_index("endpoint")
    assert inf["coverage"] == approx(cov.loc["q1_pnl", "coverage"])
    assert inf["method"] == ("hac" if cov.loc["q1_pnl", "coverage"] >= 0.90 else "weekly")
    pw = pd.read_csv(d / "power.csv").set_index(["endpoint", "method"])
    assert pw.loc[("q1_pnl", "hac"), "mde"] == approx(mde(ch["pnl"].to_numpy(), 365, "hac"))
    k0 = daily[daily["key"] == KEYS["kappa0"]].sort_values("day")["pnl"].to_numpy()
    diff = ch["pnl"].to_numpy() - k0
    assert pw.loc[("q3_diff", "weekly"), "mde"] == approx(mde(diff, 365, "weekly"))
    assert inf["mde"]["q3_diff"] == approx(pw.loc[("q3_diff", inf["method"]), "mde"])
    sz = pd.read_csv(d / "size.csv").set_index("method")
    assert sz.loc[inf["method"], "crit"] == approx(inf["crit_size_corrected"])
    assert inf["delta"] == approx(dl["delta"])
    assert pt.main("BTC", out=out) == 0 and json.loads((d / "frozen.json").read_text()) == fz  # idempotent


def test_prereg_tables_refuses_holdout_days(planted_design):
    out, d, daily = planted_design
    daily.loc[0, "day"] = pd.Timestamp("2025-12-01", tz="UTC")
    daily.to_parquet(d / "grid_daily.parquet", index=False)
    with pytest.raises(ValueError, match="holdout"):
        _load_script("prereg_tables").main("BTC", out=out)


def test_prereg_tables_missing_design(tmp_path):
    assert _load_script("prereg_tables").main("BTC", out=tmp_path) == 2


def test_prereg_tables_calendar_from_split_start(planted_design):  # a late first row leaves the first week partial
    out, d, daily = planted_design
    late = daily[daily["day"] >= pd.Timestamp("2024-12-04", tz="UTC")]
    late.to_parquet(d / "grid_daily.parquet", index=False)
    assert _load_script("prereg_tables").main("BTC", out=out) == 0
    ch = late[late["key"] == KEYS["chosen"]].sort_values("day")["pnl"].to_numpy()
    pw = pd.read_csv(d / "power.csv").set_index(["endpoint", "method"])
    assert pw.loc[("q1_pnl", "weekly"), "mde"] == approx(mde(np.r_[np.full(3, np.nan), ch], 365, "weekly"))
    assert pw.loc[("q1_pnl", "weekly"), "mde"] != approx(mde(ch, 365, "weekly"))


@pytest.mark.parametrize("swap", [False, True])
def test_prereg_tables_q2_is_ssvi_minus_mark(planted_design, swap):  # the pinned text and series match run_holdout
    out, d, daily = planted_design
    fz = {**KEYS, "currency": "BTC"}
    if swap:  # mark chosen: the sign must not flip
        fz["chosen"], fz["other_source"] = KEYS["other_source"], KEYS["chosen"]
    (d / "frozen.json").write_text(json.dumps(fz))
    assert _load_script("prereg_tables").main("BTC", out=out) == 0

    def pnl(k):
        return daily[daily["key"] == k].sort_values("day")["pnl"].to_numpy()

    diff = pnl("BTC_ssvi_h2_k1_b1_L1_q0.5_ct_c0") - pnl("BTC_mark_h2_k1_b1_L1_q0.5_ct_c0")
    pw = pd.read_csv(d / "power.csv").set_index(["endpoint", "method"])
    assert pw.loc[("q2_diff", "hac"), "design_mean"] == approx(diff.mean())
    inf = json.loads((d / "frozen.json").read_text())["inference"]
    assert "ssvi - mark" in inf["q2"] and inf["q2_ssvi"].startswith("BTC_ssvi") and inf["q2_mark"].startswith("BTC_mark")


def test_prereg_tables_pins_eth_sizing(planted_design):
    out, d, _ = planted_design
    pt = _load_script("prereg_tables")
    assert pt.main("BTC", out=out) == 0 and json.loads((d / "frozen.json").read_text())["eth_sizing_sha256"] is None
    eth = out / "design" / "ETH" / "sizing.csv"
    eth.parent.mkdir(parents=True)
    eth.write_text("name,value\nQ,10\n")
    assert pt.main("BTC", out=out) == 0
    assert json.loads((d / "frozen.json").read_text())["eth_sizing_sha256"] == pt._sha256(eth)
