"""The daily runner on a synthetic store: day cache, checkpoints, manifest, lock, grid."""

import json
import pickle
import shutil
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from pytest import approx

import synth
from volsurface import instruments

from optmm import config, flow, markouts, quote, runner, sim
from optmm.lock import BLocked
from optmm.runner import (check_manifest, day_inputs, prepare, run_config, run_grid, run_markouts, shares,
                          sum_counts)
from synth import ts

DAYS = [ts("2025-11-29"), ts("2025-11-30")]  # the design split's last two days
D_EDGE, D_HOLD1 = ts("2025-11-30"), ts("2025-12-01")
CFG = sim.SimCfg("ssvi", h=0.5, kappa=0, band=1, q=1.0)
QCFG = quote.QuoteCfg(h=0.5, kappa=0, Q=1.0, V_ref=(1e9, 1e9, 1e9), G_ref=1e12, pos_lim=10.0)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """One synthetic store (11-20 .. 12-02) and a cache prepared for DAYS, built once."""
    root = tmp_path_factory.mktemp("world")
    synth.write_store(root / "store", "BTC", "2025-11-20", "2025-12-02")
    mp = pytest.MonkeyPatch()
    mp.setenv("VOLSURFACE_DATA", str(root / "store"))
    prepare("BTC", DAYS, root / "cache", 1, "design")
    mp.undo()
    return root


@pytest.fixture
def store_root(world, monkeypatch):
    monkeypatch.setenv("VOLSURFACE_DATA", str(world / "store"))
    return world / "store"


@pytest.fixture
def cache(world, store_root, tmp_path):
    """A private copy of the prepared cache."""
    shutil.copytree(world / "cache", tmp_path / "cache")
    return tmp_path / "cache"


def write_sizing(d, x):
    p = d / "sizing.csv"
    p.write_text(f"bucket,V_ref\n0,{x}\n")
    return p


def frames(out, cfg=CFG):
    d = out / "runs" / cfg.key
    return {n: pd.read_parquet(d / f"{n}.parquet") for n in ("daily", "fills", "hedges")}


def test_resume_identical(cache, tmp_path):  # (RF5) delete the last checkpoint -> identical rows
    a = run_config(CFG, QCFG, DAYS, cache, tmp_path / "o1", DAYS[-1])
    assert a["n_fills"].sum() > 0 and a["n_hedges"].sum() > 0
    next((cache / "runs").rglob("2025-11-30.pkl")).unlink()
    b = run_config(CFG, QCFG, DAYS, cache, tmp_path / "o2", DAYS[-1])
    pd.testing.assert_frame_equal(a, b)
    for n in ("fills", "hedges"):
        pd.testing.assert_frame_equal(frames(tmp_path / "o1")[n], frames(tmp_path / "o2")[n])


def test_resume_after_a_crash_matches_uninterrupted(cache, tmp_path, monkeypatch):
    base = run_config(CFG, QCFG, DAYS, cache, tmp_path / "o1", DAYS[-1])
    shutil.rmtree(cache / "runs")
    real, n = sim.run_day, []

    def dying(*a, **k):
        n.append(1)
        if len(n) == 2:
            raise KeyboardInterrupt("killed")
        return real(*a, **k)

    monkeypatch.setattr(sim, "run_day", dying)
    with pytest.raises(KeyboardInterrupt):
        run_config(CFG, QCFG, DAYS, cache, tmp_path / "o2", DAYS[-1])
    assert len(list((cache / "runs").rglob("*.pkl"))) == 1  # day 1 only, no partial file
    assert not list((cache / "runs").rglob("*.tmp"))
    monkeypatch.setattr(sim, "run_day", real)
    pd.testing.assert_frame_equal(base, run_config(CFG, QCFG, DAYS, cache, tmp_path / "o2", DAYS[-1]))
    for n_ in ("fills", "hedges"):
        pd.testing.assert_frame_equal(frames(tmp_path / "o1")[n_], frames(tmp_path / "o2")[n_])


def test_checkpoints_not_rerun(cache, tmp_path, monkeypatch):
    a = run_config(CFG, QCFG, DAYS, cache, tmp_path / "o1", DAYS[-1])
    monkeypatch.setattr(sim, "run_day", lambda *x, **k: pytest.fail("reran a checkpointed day"))
    pd.testing.assert_frame_equal(a, run_config(CFG, QCFG, DAYS, cache, tmp_path / "o2", DAYS[-1]))


def test_checkpoint_keys(cache, tmp_path):  # keyed on the sizing hash and the configuration; probes and terminal re-key
    run_config(CFG, QCFG, DAYS, cache, tmp_path / "o", DAYS[-1])
    dirs = {p.parent for p in (cache / "runs").rglob("*.pkl")}
    assert dirs == {cache / "runs" / runner.sizing_sha(QCFG)[:8] / CFG.key}
    q2 = replace(QCFG, G_ref=2e12)
    assert runner.sizing_sha(q2) != runner.sizing_sha(QCFG) and runner.sizing_sha(replace(QCFG, h=9.0)) == \
        runner.sizing_sha(QCFG)
    r = run_config(CFG, QCFG, DAYS, cache, tmp_path / "o", DAYS[-1], probes=[ts("2025-11-30 12:00").value // 10**6])
    assert (tmp_path / "o" / "runs" / CFG.key / "probes.parquet").exists() and len(r) == 2
    with pytest.raises(ValueError):
        run_config(CFG, QCFG, [DAYS[0], ts("2025-12-02")], cache, tmp_path / "o", None)


def test_manifest_mismatch_refuses(tmp_path, monkeypatch):  # (RF5) code-hash change
    check_manifest(tmp_path)
    monkeypatch.setattr(config, "code_sha256", lambda: "changed")
    with pytest.raises(RuntimeError):
        check_manifest(tmp_path)
    check_manifest(tmp_path, clear=True)  # --clear-cache starts over under the new hash
    check_manifest(tmp_path)


def test_manifest_records_sizing_once_it_exists(tmp_path):  # prepare does not pin it; a later change raises
    check_manifest(tmp_path)
    check_manifest(tmp_path, sizing=tmp_path / "missing.csv")
    assert "sizing_sha256" not in json.loads((tmp_path / "manifest.json").read_text())
    check_manifest(tmp_path, sizing=write_sizing(tmp_path, 1.0))
    check_manifest(tmp_path, sizing=write_sizing(tmp_path, 1.0))
    with pytest.raises(RuntimeError):
        check_manifest(tmp_path, sizing=write_sizing(tmp_path, 2.0))


def test_manifest_pins_currency_and_frozen_cfg(tmp_path, monkeypatch):  # fits/ proxy/ keys carry no currency
    check_manifest(tmp_path, currency="BTC")
    check_manifest(tmp_path, currency="btc")
    with pytest.raises(RuntimeError):
        check_manifest(tmp_path, currency="ETH")
    from optmm import fits
    from volsurface.snapshot import SnapshotCfg
    monkeypatch.setattr(fits, "FROZEN_CFG", SnapshotCfg(2, 5.0, True))
    with pytest.raises(RuntimeError):
        check_manifest(tmp_path)


def test_split_start_flat(b_unlocked, cache, store_root, tmp_path):  # the first holdout day starts flat
    a = run_config(CFG, QCFG, [D_EDGE, D_HOLD1], cache, tmp_path / "a", D_HOLD1)
    b = run_config(CFG, QCFG, [D_HOLD1], cache, tmp_path / "b", D_HOLD1)
    assert a.iloc[0]["n_fills"] > 0 and a.iloc[-1]["n_fills"] > 0
    assert a.iloc[-1]["pnl"] == approx(b.iloc[0]["pnl"])


def test_split_start_flat_not_taken_from_stale_checkpoint(b_unlocked, cache, store_root, tmp_path):
    run_config(CFG, QCFG, [D_EDGE, D_HOLD1], cache, tmp_path / "a", D_HOLD1)
    tags = [pickle.loads(p.read_bytes())["tag"] for p in sorted((cache / "runs").rglob("*.pkl"))]
    assert [t[1] for t in tags] == ["2025-11-30", "2025-12-01"]  # each split's own first day starts its segment


def test_listed_seeded_across_edge(b_unlocked, cache, store_root, tmp_path):
    # an instrument whose last print before the edge is on 11-28 (inside the 7 days), expiring after the order
    tr = flow.load_trades("BTC", ts("2025-11-24"), ts("2025-11-30 21:59:59"))
    last = flow.last_print(tr)
    D_ = ts("2025-12-01")
    name = next(n for n, t in sorted(last.items()) if t < ts("2025-11-29").value // 10**6
                and runner.fits._utc(instruments.parse(n).expiry) > D_ + pd.Timedelta(days=3))
    prepare("BTC", [D_HOLD1], cache, 1, "holdout")
    inp = day_inputs("BTC", D_HOLD1, cache, False)
    assert inp.prior_last[name] == last[name]
    row = pd.DataFrame({"timestamp": [ts("2025-12-01 00:00:05").value // 10**6], "trade_id": ["1"],
                        "instrument_name": [name], "direction": ["buy"], "amount": [1.0], "price": [0.01],
                        "index_price": [1.0]})
    o = flow.build_orders(row)
    assert flow.listed(o, inp.print_t, inp.prior_last, 1000)[0]
    assert not flow.listed(o, inp.print_t, {}, 1000)[0]  # without the seed the instrument is unlisted


def test_prior_chain_equals_direct_seed(cache, store_root):
    prepare("BTC", DAYS, cache, 1, "design")
    d1 = pickle.loads(runner._day_file(cache, DAYS[1]).read_bytes())
    chain = runner._next_prior(*(lambda d: (d["prior_last"], d["print_t"]))(
        pickle.loads(runner._day_file(cache, DAYS[0]).read_bytes())), DAYS[0])
    assert chain == d1["prior_last"] == runner._seed_prior("BTC", DAYS[1])


def test_combos_only_in_combo_row(cache, tmp_path):  # same day cache; c0 has no combo fills, c1 may
    c0, c1 = (run_config(replace(CFG, combos=c), QCFG, DAYS, cache, tmp_path / f"c{int(c)}", DAYS[-1])
              for c in (False, True))
    assert c1["n_fills"].sum() > c0["n_fills"].sum() and len(list((cache / "day").glob("*.pkl"))) == len(DAYS)
    f0 = frames(tmp_path / "c0", replace(CFG, combos=False))["fills"]
    inp = day_inputs("BTC", DAYS[0], cache, False)
    combo_tids = {t for t in inp.orders.tid[np.repeat(inp.orders.combo, np.diff(inp.orders.offsets))]}
    assert combo_tids and not any(set(t) & combo_tids for t in f0["tids"])


def test_lock_before_cache_read(b_locked, tmp_path, monkeypatch):  # holdout checkpoint on disk; BLocked; no pickle read
    (tmp_path / "day").mkdir()
    (tmp_path / "day" / "2025-12-02.pkl").write_bytes(b"x")
    for n in ("load", "loads"):
        monkeypatch.setattr(pickle, n, lambda *a, **k: pytest.fail("cache read"))
    with pytest.raises(BLocked):
        day_inputs("BTC", ts("2025-12-02"), tmp_path, False)
    with pytest.raises(BLocked):
        run_config(CFG, QCFG, [ts("2025-12-02")], tmp_path, tmp_path / "o", None)
    with pytest.raises(BLocked):
        prepare("BTC", [ts("2025-12-02")], tmp_path, 1, "holdout")


def test_counts_and_shares(cache, tmp_path):
    run_config(CFG, QCFG, DAYS, cache, tmp_path / "o", DAYS[-1])
    j = json.loads((tmp_path / "o" / "runs" / CFG.key / "counts.json").read_text())
    per_day = list(j["days"].values())
    assert j["total"]["orders"] == sum(c["orders"] for c in per_day) and j["total"]["n_days"] == 2
    assert j["total"]["src_und"]["index"] + j["total"]["src_und"].get("perp", 0) == j["total"]["quoted"]
    assert sum(j["shares"]["src_fair"].values()) == approx(1.0)
    assert sum_counts([{"a": 1, "b": {"x": 2}}, {"a": 3, "b": {"x": 1, "y": 1}}]) == \
        {"a": 4, "b": {"x": 3, "y": 1}, "n_days": 2}
    assert shares({"orders": 10, "quoted": 5, "not_quoted": {"stale": 1}, "src_fair": {"ssvi": 5},
                   "n_days": 1, "stale_und_hours": 6})["stale_und_hours"] == approx(0.25)


def test_markouts_summed_per_day(cache, tmp_path):
    run_config(CFG, QCFG, DAYS, cache, tmp_path / "o", DAYS[-1])
    fl = frames(tmp_path / "o")["fills"]
    fl = fl.assign(tids=fl["tids"].map(tuple))
    sub = pd.concat([fl.head(10), fl.tail(10)]).sample(frac=1.0, random_state=0)  # both days, the end, unsorted in
    m = run_markouts(sub, "BTC", cache, "design", leaveout=False)
    whole = markouts.compute(sub.sort_values(["t_ms", "oid"], kind="stable"), "BTC", cache, "design", False)
    day = sub["t_ms"] // 86_400_000
    assert day.nunique() == 2 and m.attrs["truncated"] == whole.attrs["truncated"] > 0
    pd.testing.assert_frame_equal(m, whole)
    assert m.index.tolist() == sub.sort_values(["t_ms", "oid"], kind="stable").index.tolist()


def test_grid_and_prepare_in_spawn_processes(cache, tmp_path):
    cfgs = [CFG, replace(CFG, band=2)]
    seen = []

    def qcfg_of(c):
        seen.append(c.key)
        return QCFG

    g = run_grid(cfgs, qcfg_of, DAYS, cache, tmp_path / "o", 2)
    assert seen == [c.key for c in cfgs] and list(g["key"].unique()) == [c.key for c in cfgs] and len(g) == 4
    pd.testing.assert_frame_equal(g[g["key"] == CFG.key].drop(columns="key").reset_index(drop=True),
                                  run_config(CFG, QCFG, DAYS, cache, tmp_path / "o2", DAYS[-1]))
    shutil.rmtree(cache / "fits")
    prepare("BTC", DAYS, cache, 2, "design")  # fits rebuilt by two spawn workers, same files
    assert len(list((cache / "fits").glob("*.pkl"))) == 49  # 11-28 23:00 .. 11-30 23:00


def test_terminal_derived_per_day():
    days = [ts("2025-11-29"), ts("2025-11-30"), ts("2025-12-01")]
    assert [runner._is_terminal(d, days) for d in days] == [False, True, False]
    assert runner._is_terminal(ts("2026-12-02"), [ts("2026-12-01"), ts("2026-12-02")])
    assert not runner._is_terminal(ts("2026-12-01"), [ts("2026-12-01"), ts("2026-12-02")])


def test_span_across_the_edge_closes_design_day_terminal(b_unlocked, cache, store_root, tmp_path, monkeypatch):
    (cache / "day" / "2025-11-30.pkl").unlink()
    ends, cur = [], []
    real_in, spies = runner.day_inputs, {}

    for n in ("load_trades", "load_candles", "load_funding", "load_delivery"):
        spies[n] = getattr(runner.store, n)

        def spy(*a, _n=n, **k):
            ends.append((cur[-1] if cur else None, pd.Timestamp(a[2] if _n != "load_delivery" else a[2])))
            return spies[_n](*a, **k)
        monkeypatch.setattr(runner.store, n, spy)

    def day_inputs_spy(currency, day, cache_, terminal):
        cur.append(day)
        try:
            return real_in(currency, day, cache_, terminal)
        finally:
            cur.pop()

    monkeypatch.setattr(runner, "day_inputs", day_inputs_spy)
    run_config(CFG, QCFG, [D_EDGE, D_HOLD1], cache, tmp_path / "o", D_HOLD1)  # a caller's terminal_day is ignored
    assert pickle.loads(runner._day_file(cache, D_EDGE).read_bytes())["terminal"] is True
    late = [e for d, e in ends if d == D_EDGE and e >= D_HOLD1]
    assert ends and not late


def test_day_inputs_and_markouts_check_the_manifest(cache, store_root, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "code_sha256", lambda: "changed")
    with pytest.raises(RuntimeError):
        day_inputs("BTC", DAYS[0], cache, False)
    with pytest.raises(RuntimeError):
        run_markouts(synth.fills_df(), "BTC", cache, "design", False)


def test_manifest_missing_beside_a_populated_cache_refuses(cache, store_root):
    (cache / "manifest.json").unlink()
    with pytest.raises(RuntimeError, match="no manifest.json"):
        check_manifest(cache)
    with pytest.raises(RuntimeError):
        day_inputs("BTC", DAYS[0], cache, False)
    check_manifest(cache, clear=True)
    assert (cache / "manifest.json").exists() and not (cache / "fits").exists()
