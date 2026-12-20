"""Design sizing, grid, selection, rolling origin, frozen set and the descriptive tables."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pytest import approx
from volsurface import stats

import synth
from optmm import fair, flow, market, quote, sim
from optmm.report import by_bucket
from optmm.select import (day_flow, flow_greeks, frozen, grid_cfgs, parse_key, pick, rolling, sizing, summarize)

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- helpers

def flow_bucket0_daily_net(nets, size_median):
    """A flow frame: on day i, bucket-0 orders netting ``nets[i]`` USD per vol point of vega (two orders a day,
    3 * net and -2 * net), each of size ``size_median`` (so the median taker size is ``size_median``)."""
    rows = []
    for i, n in enumerate(nets):
        d = pd.Timestamp("2025-01-01", tz="UTC") + pd.Timedelta(days=i)
        rows += [(d, 0, 3.0 * n, 0.5 * n, size_median), (d, 0, -2.0 * n, -0.25 * n, size_median)]
    return pd.DataFrame(rows, columns=["day", "bucket", "vega", "gamma", "size"])


KEYS = [c.key for c in grid_cfgs("BTC")][:6]


def daily_of(months, last_month_shift=0.0, seed=0):
    """Daily rows (day, pnl, n_fills) of a few grid keys over ``months`` calendar months from 2025-01."""
    rng = np.random.default_rng(seed)
    days = pd.date_range("2025-01-01", periods=400, freq="D", tz="UTC")
    days = days[days < pd.Timestamp("2025-01-01", tz="UTC") + pd.DateOffset(months=months)]
    last = days.month == days[-1].month
    out = {}
    for j, k in enumerate(KEYS):
        pnl = rng.normal(0.1 * j, 1.0, len(days)) + np.where(last, last_month_shift, 0.0)
        out[k] = pd.DataFrame({"day": days, "pnl": pnl, "n_fills": rng.integers(0, 3, len(days))})
    return out


def planted_fills():
    """Eight fills, one per (moneyness level, tenor bucket, hour) pattern, with every markout column."""
    n = 8
    k = np.array([-0.3, -0.1, 0.0, 0.1, 0.3, 0.0, -0.1, 0.1])
    t = pd.Timestamp("2025-03-07", tz="UTC").value // 1_000_000 + np.arange(n) * 3 * 3_600_000
    f = synth.fills_df(t_ms=t, our_side=[1, -1] * 4, qty=[1.0] * n, price=[0.010] * n)
    f["k"], f["bucket"], f["taker_total"] = k, [0, 1, 2, 0, 1, 2, 0, 1], np.arange(1, n + 1, dtype=float)
    f["S"] = 100_000.0
    f["fair_own"], f["fair_mark"] = 0.011, 0.012
    f["edge_ref"] = f["our_side"] * f["qty"] * (0.0105 - f["price"]) * f["S"]
    for c in ("mo_d1", "mo_d5", "mo_d60", "mo_th1", "mo_th2", "mo_vol1", "mo_vol2"):
        f[c] = 1.0
    return f


# ---------------------------------------------------------------- the brief's tests

def test_sizing_formula():
    assert sizing(flow_bucket0_daily_net([2, -4, 6], size_median=2), 1.0)["V_ref"][0] == approx(5 * 4 * 1 / 2)


def test_pick_excludes_low_fill_days():  # best t at 94% of max fill-days -> excluded; 95% stays
    s = pd.DataFrame({"key": ["A", "B"], "mean": [1.0, 1.0], "sd": [1.0, 1.0], "hac_t": [3.0, 2.0],
                      "n_days": [365, 365], "fill_days": [94, 100]})
    assert pick(s) == "B" and pick(s.assign(fill_days=[95, 100])) == "A"


def test_rolling_no_lookahead():  # changing the last month changes only the last origin's row
    a, b = rolling(daily_of(months=4)), rolling(daily_of(months=4, last_month_shift=100.0))
    assert a.iloc[:-1].equals(b.iloc[:-1]) and not a.equals(b)


def test_frozen_kappa_alt():  # chosen kappa 0 -> alt 1; chosen 3 -> alt 3
    S = pd.DataFrame({"key": [c.key for c in grid_cfgs("BTC")]})
    K = lambda k: f"BTC_ssvi_h2_k{k}_b1_L1_q0.5_ct_c0"  # noqa: E731
    assert frozen(S, K(0))["kappa_alt"] == K(1) and frozen(S, K(3))["kappa_alt"] == K(3) and \
        frozen(S, K(3))["kappa0"] == K(0)


def test_grid_size():
    assert len(grid_cfgs("BTC")) == 54


def test_by_bucket_columns():
    t = by_bucket(planted_fills())
    assert {"by", "level", "edge_ref", "edge_own", "edge_mark", "mo_d5"} <= set(t.columns) and \
        set(t["by"]) == {"moneyness", "tenor", "size_decile", "hour"}


# ---------------------------------------------------------------- sizing flow: strictly before t (carry)

def _flow(p, strict=True):
    inp = p.inp
    if strict:
        return day_flow(inp)
    o = sim._subset(inp.orders, ~inp.orders.combo)
    listed = flow.listed(o, inp.print_t, inp.prior_last, 0)
    return flow_greeks(o, fair.quote_inputs(o, inp.dm, inp.mb, "ssvi", 0, listed), inp.dm)


def test_sizing_flow_ignores_the_orders_own_index_print():
    t = synth.to_ms("2025-03-07 00:30:00.250")  # the first taker order, whose own index print is x 1.5
    a, b = _flow(synth.planted_day()), _flow(synth.planted_day(own_perturbed=True))
    assert len(a) > 24 and (a["t_ms"] == t).sum() == 1
    pd.testing.assert_frame_equal(a, b)
    # the test bites: at L = 0 with data at or before t, the order's own index print moves its forward and greeks
    a0, b0 = _flow(synth.planted_day(), strict=False), _flow(synth.planted_day(own_perturbed=True), strict=False)
    assert (a0["t_ms"] == t).sum() == 1 and (b0["t_ms"] == t).sum() == 0  # F x 1.5 puts it out of scope


def test_flow_greeks_values():
    p = synth.planted_day()
    f = day_flow(p.inp)
    o = sim._subset(p.inp.orders, ~p.inp.orders.combo)
    listed = flow.listed(o, p.inp.print_t, p.inp.prior_last, 1)
    qi = fair.quote_inputs(o, p.dm, p.inp.mb, "ssvi", 1, listed)
    j = int(np.flatnonzero(qi.in_scope)[0])
    i = int(o.inst[j])
    S = market.spot_at(p.dm, int(qi.t_q[j]))
    v1, g1 = quote.unit_greeks(qi.F[j], o.strike[i], qi.T[j], qi.sigma[j], o.kind[i], S)
    r = f.iloc[0]
    assert r["vega"] == approx(o.side[j] * o.total[j] * v1, rel=1e-12)
    assert r["gamma"] == approx(o.side[j] * o.total[j] * g1, rel=1e-12)
    assert r["size"] == o.total[j] and r["day"] == synth.PD_DAY
    assert len(f) == int(qi.in_scope.sum())  # every in-scope order has a fit on the planted day


def test_sizing_gamma_and_medians():
    f = flow_bucket0_daily_net([2, -4, 6], size_median=2)
    s = sizing(f, 1.0)
    assert s["med_vega"][0] == approx(4) and s["med_gamma"] == approx(1.0) and s["med_size"] == approx(2)
    assert s["G_ref"] == approx(5 * 1.0 * 1 / 2) and s["V_ref"][1] == 0.0  # Q = 1 < size 2: factor Q / size


def test_sizing_factor_caps_at_the_taker_size():  # Q = 1 above the median size 0.5: factor min(Q, m) / m = 1
    s = sizing(flow_bucket0_daily_net([2, -4, 6], size_median=0.5), 1.0)
    assert s["V_ref"][0] == approx(5 * 4 * 1.0) and s["G_ref"] == approx(5 * 1.0 * 1.0)
    s = sizing(flow_bucket0_daily_net([2, -4, 6], size_median=0.5), 0.25)  # Q below it again: 0.25 / 0.5
    assert s["V_ref"][0] == approx(5 * 4 * 0.5)


# ---------------------------------------------------------------- selection

def test_summarize_hac_5_lags():
    d = daily_of(months=3)
    s = summarize(d).set_index("key")
    x = d[KEYS[2]]["pnl"].to_numpy()
    r = s.loc[KEYS[2]]
    assert r["hac_t"] == approx(stats.hac_t(x, lags=5)) and r["mean"] == approx(x.mean())
    assert r["sd"] == approx(x.std(ddof=1)) and r["n_days"] == len(x)
    assert r["fill_days"] == int((d[KEYS[2]]["n_fills"] > 0).sum())


def test_pick_ties_smaller_h_kappa_b_then_ssvi():
    keys = ["BTC_mark_h1_k0_b0.5_L1_q0.5_ct_c0", "BTC_ssvi_h1_k0_b1_L1_q0.5_ct_c0",
            "BTC_ssvi_h2_k0_b0.5_L1_q0.5_ct_c0", "BTC_ssvi_h1_k1_b0.5_L1_q0.5_ct_c0"]
    s = pd.DataFrame({"key": keys, "hac_t": 2.0, "fill_days": 100})
    # smaller h first, then kappa, then b, then ssvi
    assert pick(s) == "BTC_mark_h1_k0_b0.5_L1_q0.5_ct_c0"
    s2 = s.assign(key=[*keys[:3], "BTC_ssvi_h1_k0_b0.5_L1_q0.5_ct_c0"])
    assert pick(s2) == "BTC_ssvi_h1_k0_b0.5_L1_q0.5_ct_c0"


def test_parse_key_round_trips():
    for c in grid_cfgs("BTC") + grid_cfgs("ETH"):
        assert parse_key(c.key) == c


def test_frozen_other_source_and_exclusion():
    keys = [c.key for c in grid_cfgs("BTC")]
    t = np.linspace(1, 0, len(keys))  # ssvi keys come first: an ssvi pick
    s = pd.DataFrame({"key": keys, "hac_t": t, "fill_days": 100})
    mark = [k for k in keys if "_mark_" in k]
    best_mark = max(mark, key=lambda k: float(s.set_index("key").loc[k, "hac_t"]))
    s.loc[s["key"] == best_mark, "fill_days"] = 90  # excluded relative to the grid's maximum
    chosen = pick(s)
    fz = frozen(s, chosen)
    assert "_ssvi_" in chosen and fz["chosen"] == chosen and "_mark_" in fz["other_source"]
    assert fz["other_source"] != best_mark


def test_rolling_rows():
    r = rolling(daily_of(months=4))
    assert list(r["origin"]) == ["2025-02", "2025-03", "2025-04"] and set(r["chosen"]) <= set(KEYS)
    d = daily_of(months=4)
    first = r.iloc[0]
    x = d[first["chosen"]]
    m = x["day"].dt.month == 2
    assert first["oos_mean"] == approx(x.loc[m, "pnl"].mean()) and first["oos_n_days"] == int(m.sum())


def test_by_bucket_values():
    f = planted_fills()
    t = by_bucket(f).set_index(["by", "level"])
    assert t["n"].groupby(level="by").sum().eq(len(f)).all()
    h0 = t.loc[("hour", "0")]
    assert h0["n"] == 1 and h0["edge_own"] == approx(1 * 1.0 * (0.011 - 0.010) * 100_000)
    assert h0["edge_mark"] == approx(0.002 * 100_000) and h0["mo_d5"] == 1.0
    assert set(t.loc["tenor"].index) == {"(0,7]", "(7,30]", "(30,120]"}
    assert t.loc["size_decile"]["n"].sum() == len(f)
    assert t.loc[("moneyness", "(-0.35,-0.15]")]["n"] == 1
    f.loc[f.index[1:], "fair_mark"] = np.nan  # only the hour-0 fill has a mark: n_mark and edge_ref over it alone
    t = by_bucket(f).set_index(["by", "level"])
    assert t.loc["hour"]["n_mark"].sum() == 1 and t.loc[("hour", "3")]["n_mark"] == 0
    assert t.loc[("hour", "0")]["edge_ref_marked"] == approx(f["edge_ref"].iloc[0])
    assert np.isnan(t.loc[("hour", "3")]["edge_ref_marked"]) and t.loc["tenor"]["n_mark"].sum() == 1


# ---------------------------------------------------------------- the script on a synthetic store

@pytest.fixture(scope="module")
def design_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("design")
    synth.write_store(root / "store", "BTC", "2025-11-20", "2025-11-30")
    mp = pytest.MonkeyPatch()
    mp.setenv("VOLSURFACE_DATA", str(root / "store"))
    rd = _load_script("run_design")
    rc = rd.main("BTC", smoke=True, days=("2025-11-28", "2025-11-30"), out=root / "results", processes=1,
                 stages=["prepare", "flow", "sizing", "grid", "select", "frozen", "attribution"])
    mp.undo()
    return rc, root / "results" / "design" / "BTC", rd


def test_run_design_smoke(design_run):
    rc, d, rd = design_run
    assert rc == 0
    fl = pd.read_parquet(d / "flow.parquet")
    assert len(fl) > 0 and set(fl["bucket"]) <= {0, 1, 2}
    sz = rd.read_sizing(d / "sizing.csv")
    assert all(v > 0 for v in sz["V_ref"]) and sz["G_ref"] > 0 and sz["Q"] == 1.0 and sz["pos_lim"] == 10.0
    s = pd.read_csv(d / "summary.csv")
    assert len(s) == 4 and set(s["n_days"]) == {3}
    fz = json.loads((d / "frozen.json").read_text())
    assert fz["chosen"] in set(s["key"]) and fz["kappa0"].count("_k0_") == 1
    assert {"chosen", "other_source", "kappa0", "kappa_alt"} <= set(fz)
    a = pd.read_csv(d / "attribution.csv")
    assert set(a["role"]) >= {"chosen"} and {"pnl", "settlement", "edge_ref"} <= set(a.columns)


def test_run_design_eth_only_sizing(tmp_path):
    rd = _load_script("run_design")
    assert rd.main("ETH", stages=["grid"], out=tmp_path) == 2


def test_markouts_stage_two_fills(design_run, tmp_path, monkeypatch):  # leave-out on the sampled order only
    import shutil

    from optmm.markouts import lo_sampled

    _, d, rd = design_run
    root = d.parents[2]
    shutil.copytree(root / "results", tmp_path / "results")
    monkeypatch.setenv("VOLSURFACE_DATA", str(root / "store"))
    dd = tmp_path / "results" / "design" / "BTC"
    fz = json.loads((dd / "frozen.json").read_text())
    keys = {fz[r] for r in rd.ROLES}
    fills = pd.read_parquet(dd / "runs" / fz["chosen"] / "fills.parquet")
    day0 = pd.to_datetime(fills["t_ms"], unit="ms", utc=True).dt.hour < 20
    two = fills[day0].head(2).copy()
    two["oid"] = [4006, 4242]
    assert lo_sampled(4006) and not lo_sampled(4242)
    for k in keys:
        rd.runner._write_parquet(two, dd / "runs" / k / "fills.parquet")
    rc = rd.main("BTC", smoke=True, days=("2025-11-28", "2025-11-30"), out=tmp_path / "results", processes=1,
                 stages=["markouts"])
    assert rc == 0
    for k in keys:
        m = pd.read_parquet(dd / "runs" / k / "markouts.parquet")
        assert len(m) == 2 and m["lo_sampled"].tolist() == [True, False]
        assert np.isfinite(m.loc[m.index[0], "mo_vol1"]) and np.isnan(m.loc[m.index[1], ["mo_th1", "mo_vol1"]]).all()
        assert np.isfinite(m["mo_d5"]).all()
        j = json.loads((dd / "runs" / k / "markouts.json").read_text())
        assert j["n_fills"] == 2 and j["lo_sampled"] == 1
