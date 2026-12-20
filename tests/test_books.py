"""Forward fill-rule validation: the recorded books (lock, truncated tail), the beat / inside / fill-rate measures,
the mid-vs-ssvi offset, and run_forward's download partition and gate."""

import gzip
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pytest import approx
from volsurface import black76, download

import synth
from optmm import books, config, lock
from optmm.books import beat_share, fill_rate_inside, inside, load_books, mid_offset, missed_flow_upper
from optmm.lock import BLocked
from synth import DAY0, E0, flat_fit, planted_iv, to_ms, ts

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
T0 = to_ms("2026-12-19 10:00")
INST = "BTC-25DEC26-100000-C"


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


run_forward = _load_script("run_forward")


def _load_script_from_tests(name):
    spec = importlib.util.spec_from_file_location(f"_{name}", Path(__file__).resolve().parent / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fills_df(**cols):
    """``synth.fills_df`` with ``inst`` (the instrument name in the sim's fills) defaulting to INST."""
    n = len(next(iter(cols.values())))
    return synth.fills_df(**{"inst": [INST] * n, **cols})


def book_df(rows, inst=INST):
    """A ``load_books`` frame from ``(ts_ms, bid_price, ask_price)`` rows of one instrument."""
    t, b, a = (list(x) for x in zip(*rows, strict=True))
    n = len(t)
    return pd.DataFrame({"ts": np.asarray(t, np.int64), "instrument_name": [inst] * n, "bid_price": b,
                         "ask_price": a, "mark_price": np.full(n, np.nan), "mark_iv": np.full(n, np.nan),
                         "underlying_price": np.full(n, np.nan)})


def write_books_gz(root, currency, day, n_snapshots, truncate_tail=False):
    """``{root}/forward/books/{currency}/{day}.jsonl.gz`` as A's recorder writes it (one gzip member per 5-minute
    snapshot); ``truncate_tail`` cuts the last member short, as a file read while the recorder appends."""
    f = Path(root) / "forward" / "books" / currency / f"{day}.jsonl.gz"
    f.parent.mkdir(parents=True, exist_ok=True)
    t0 = to_ms(day)
    for i in range(n_snapshots):
        opts = [{"instrument_name": INST, "bid_price": 0.01, "ask_price": 0.011, "mark_price": 0.0105,
                 "mark_iv": 55.0, "underlying_price": 100_000.0, "volume": 1.0},
                {"instrument_name": "BTC-25DEC26-90000-P", "bid_price": None, "ask_price": 0.002,
                 "mark_price": 0.0015, "mark_iv": 60.0, "underlying_price": 100_000.0, "volume": 0.0}]
        line = json.dumps({"ts": t0 + i * 300_000, "options": opts, "perp": {}, "futures": []})
        with gzip.open(f, "ab") as g:
            g.write(line.encode() + b"\n")
    if truncate_tail:
        b = f.read_bytes()
        f.write_bytes(b[:-12])
    return f


# ---------------------------------------------------------------- run_forward

def test_download_only_own_partition(b_unlocked, tmp_path, monkeypatch):  # run_day patched: every root == $OPTMM_DATA
    roots = []
    monkeypatch.setenv("OPTMM_DATA", str(tmp_path))
    monkeypatch.setattr(download, "run_day", lambda cur, d, root: roots.append(root) or {})
    run_forward.main("BTC", stages=["download"], out=tmp_path)
    assert roots and all(Path(r) == tmp_path for r in roots)


def test_download_days(b_unlocked, tmp_path, monkeypatch):
    days = []
    monkeypatch.setenv("OPTMM_DATA", str(tmp_path))
    monkeypatch.setattr(run_forward, "_yesterday", lambda: ts("2026-12-20"))
    monkeypatch.setattr(download, "run_day", lambda cur, d, root: days.append((cur, d)) or {})
    assert run_forward.main("BTC", stages=["download"], out=tmp_path) == 0
    assert days[0] == ("BTC", ts("2026-11-23").date()) and days[-1] == ("BTC", ts("2026-12-20").date())
    assert len(days) == 28


def test_refuses_locked_and_unregistered(b_locked, tmp_path, monkeypatch):
    monkeypatch.setenv("OPTMM_DATA", str(tmp_path / "data"))
    monkeypatch.setattr(download, "run_day", lambda *a: pytest.fail("downloaded while locked"))
    assert run_forward.main("BTC", stages=["download"], out=tmp_path / "out") == 1
    (b_locked / "HOLDOUT_UNLOCK").write_text("x\n")
    assert run_forward.main("BTC", stages=["simulate"], out=tmp_path / "out") == 1  # no frozen.json / prereg
    assert not (tmp_path / "out").exists()


def test_refuses_code_not_the_designs(b_unlocked, tmp_path, monkeypatch):  # the holdout gate, reused
    th = _load_script_from_tests("test_holdout")
    out = tmp_path / "results"
    th.write_design_outputs(out, {**th.FROZEN, "inference": th.INFERENCE})
    monkeypatch.setattr(config, "code_sha256", lambda: "cd" * 32)
    assert run_forward.main("BTC", stages=["simulate"], out=out) == 1
    assert sorted(p.name for p in out.iterdir()) == ["design"]


def test_refuses_empty_books_and_unsimulated(b_unlocked, tmp_path, monkeypatch):
    """simulate refuses with no recorded snapshot in range; validate refuses without simulate's record or when the
    record is another configuration's. Neither writes anything."""
    th = _load_script_from_tests("test_holdout")
    out = tmp_path / "results"
    th.write_design_outputs(out, {**th.FROZEN, "inference": th.INFERENCE})
    monkeypatch.setenv("OPTMM_DATA", str(tmp_path / "data"))
    monkeypatch.setattr(books, "BOOKS_ROOT", tmp_path / "vsd")
    monkeypatch.setattr(run_forward, "_yesterday", lambda: ts("2026-12-20"))
    write_books_gz(tmp_path / "vsd", "BTC", "2026-12-21", n_snapshots=2)  # after the range
    assert run_forward.main("BTC", stages=["download", "simulate"], out=out) == 1
    assert run_forward.main("BTC", stages=["validate"], out=out) == 1
    assert sorted(p.name for p in out.iterdir()) == ["design"]
    d = out / "forward" / "BTC"
    d.mkdir(parents=True)
    (d / "simulate.json").write_text(json.dumps({"key": th.FROZEN["other_source"], "first": "2026-12-01",
                                                 "last": "2026-12-20", "n": 20}))
    assert run_forward.main("BTC", stages=["validate"], out=out) == 1
    assert sorted(p.name for p in d.iterdir()) == ["simulate.json"]


# ---------------------------------------------------------------- measures

def test_beat_share():  # buy beats if price > best bid, sell beats if price < best ask
    fl = fills_df(t_ms=[T0] * 4, our_side=[1, -1, 1, -1], price=[0.0105, 0.0108, 0.0095, 0.0115])
    assert beat_share(fl, book_df([(T0 - 1000, 0.0100, 0.0110)])) == 0.5


def test_beat_share_needs_a_snapshot_at_or_before():
    fl = fills_df(t_ms=[T0, T0 - 1, T0 + 400_000], our_side=[1, 1, 1], price=[0.0105, 0.0095, 0.0095])
    assert beat_share(fl, book_df([(T0, 0.0100, 0.0110)])) == 1.0  # one before the snapshot, one too stale
    assert np.isnan(beat_share(fl.iloc[1:2], book_df([(T0, 0.0100, 0.0110)])))


def test_inside_and_fill_rate():
    pr = pd.DataFrame({"ts": [T0, T0 + 300_000], "instrument_name": [INST] * 2, "bid": [0.0102, 0.0090],
                       "ask": [0.0108, 0.0095]})
    ins = inside(pr, book_df([(T0, 0.0100, 0.0110), (T0 + 300_000, 0.0100, np.nan)]))
    assert ins.inside_bid.tolist() == [True, False] and ins.missing_side.tolist() == [False, True]
    assert fill_rate_inside(ins, fills_df(t_ms=[T0 + 60_000], our_side=[1], inst=[INST]), 300_000) == 0.5


def test_fill_rate_window_and_side():
    pr = pd.DataFrame({"ts": [T0], "instrument_name": [INST], "bid": [0.0102], "ask": [0.0108]})
    ins = inside(pr, book_df([(T0, 0.0100, 0.0110)]))
    late = fills_df(t_ms=[T0 + 300_000], our_side=[1])  # the next snapshot's window
    other = fills_df(t_ms=[T0 + 1], our_side=[1], inst=["BTC-25DEC26-90000-P"])
    assert fill_rate_inside(ins, late, 300_000) == 0.0 and fill_rate_inside(ins, other, 300_000) == 0.0
    assert fill_rate_inside(ins, fills_df(t_ms=[T0, T0 + 5], our_side=[-1, 1]), 300_000) == 1.0


def test_missed_flow_upper():
    assert missed_flow_upper(0.4, 0.25) == approx(0.3)
    assert np.isnan(missed_flow_upper(0.4, float("nan")))


def test_load_books_truncated_tail(b_unlocked, tmp_path):
    write_books_gz(tmp_path, "BTC", "2026-12-19", n_snapshots=3, truncate_tail=True)
    df = load_books("BTC", ts("2026-12-19"), ts("2026-12-19 23:59"), root=tmp_path)
    assert df.ts.nunique() == 2
    assert list(df.columns) == ["ts", "instrument_name", "bid_price", "ask_price", "mark_price", "mark_iv",
                                "underlying_price"]
    assert df["bid_price"].isna().sum() == 2  # a null bid is a missing side
    assert df.attrs["gaps"] == [{"day": "2026-12-19", "n": 2, "expected": 288, "gzip_error": "tail", "file": True}]


def test_load_books_gaps(b_unlocked, tmp_path):
    """A corrupt member mid-file stops the read there ("mid"); a missing day file and a partial range are counted."""
    f = write_books_gz(tmp_path, "BTC", "2026-12-19", n_snapshots=1)
    good = f.read_bytes()
    write_books_gz(tmp_path / "b", "BTC", "2026-12-19", n_snapshots=2)
    f.write_bytes(good + b"not a gzip member" + (tmp_path / "b" / f.relative_to(tmp_path)).read_bytes())
    df = load_books("BTC", ts("2026-12-19 12:00"), ts("2026-12-20 23:59:59"), root=tmp_path)
    assert df.empty  # the one good snapshot (00:00) is before the range
    assert df.attrs["days"] == [{"day": "2026-12-19", "n": 0, "expected": 144, "gzip_error": "mid", "file": True},
                                {"day": "2026-12-20", "n": 0, "expected": 288, "gzip_error": None, "file": False}]
    df = load_books("BTC", ts("2026-12-19"), ts("2026-12-19 23:59:59"), root=tmp_path)
    assert df.ts.nunique() == 1 and df.attrs["gaps"][0]["gzip_error"] == "mid"


def test_books_locked(b_locked, tmp_path):
    with pytest.raises(BLocked):
        load_books("BTC", ts("2026-12-19"), ts("2026-12-20"), root=tmp_path)


def test_mid_offset_planted():
    """Books priced 1 vol point above the planted fit read +1 vp in the fit's bucket; out of scope rows drop."""
    H = DAY0 + pd.Timedelta(hours=10)
    dm = synth._flat_dm()
    fit = flat_fit(H)
    F, T, t = synth.SPOT0["BTC"], (E0 - H).total_seconds() / (365 * 86_400), to_ms(H)
    rows = []
    for K, kind in ((90_000.0, "P"), (100_000.0, "C"), (110_000.0, "C"), (200_000.0, "C")):
        px = float(black76.price_coin(F, K, T, float(planted_iv(F, K, T)) + 0.01, kind))
        rows.append({"ts": t, "instrument_name": synth.opt_name("BTC", E0, K, kind), "bid_price": px * 0.999,
                     "ask_price": px * 1.001, "mark_price": px, "mark_iv": np.nan, "underlying_price": F})
    out = mid_offset(pd.DataFrame(rows), lambda t_ms: fit, lambda t_ms: dm)
    b1 = out[out["bucket"] == "1"].iloc[0]
    assert b1["n"] == 3 and b1["mean_vp"] == approx(1.0, abs=0.01)


def test_simulate_validate_synthetic(b_unlocked, tmp_path, monkeypatch):
    """One synthetic forward day end to end: the chosen configuration runs from $OPTMM_DATA into the forward cache
    with probes at the recorded snapshot times, and validate writes the labelled summary; nothing else is touched."""
    th = _load_script_from_tests("test_holdout")
    data, out = tmp_path / "data", tmp_path / "results"
    st = synth.write_store(data, "BTC", "2026-11-30", "2026-12-01")
    th.write_design_outputs(out, {**th.FROZEN, "inference": th.INFERENCE})
    monkeypatch.setenv("OPTMM_DATA", str(data))
    monkeypatch.delenv("VOLSURFACE_DATA", raising=False)
    monkeypatch.setattr(run_forward, "_yesterday", lambda: ts("2026-12-01"))
    monkeypatch.setattr(lock, "RECORDER_START", ts("2026-12-01"))
    monkeypatch.setattr(books, "BOOKS_ROOT", tmp_path / "vsd")
    f = tmp_path / "vsd" / "forward" / "books" / "BTC" / "2026-12-01.jsonl.gz"
    f.parent.mkdir(parents=True)
    tr = pd.concat(pd.read_parquet(p) for p in data.rglob("trades/BTC/option/2026-12-01.parquet"))
    inst = tr.drop_duplicates("instrument_name")[["instrument_name", "expiry", "strike", "opt_kind"]]
    for h in range(24):  # hourly snapshots, the book 20% either side of PLANTED's price at the hour's forward
        t = to_ms("2026-12-01") + h * 3_600_000
        S = float(st["spot"].loc[t])
        opts = []
        for r in inst.itertuples():
            T = (to_ms(r.expiry) - t) / synth.YEAR_MS
            if T <= 0:
                continue
            F = S * np.exp(synth.BASIS * T)
            p = float(black76.price_coin(F, r.strike, T, float(planted_iv(F, r.strike, T)), r.opt_kind))
            opts.append({"instrument_name": r.instrument_name, "bid_price": 0.8 * p, "ask_price": 1.2 * p,
                         "mark_price": p, "mark_iv": 60.0, "underlying_price": S})
        with gzip.open(f, "ab") as g:
            g.write(json.dumps({"ts": t, "options": opts}).encode() + b"\n")
    assert run_forward.main("BTC", stages=["simulate", "validate"], out=out, processes=1) == 0
    assert "VOLSURFACE_DATA" not in os.environ
    d = out / "forward" / "BTC"
    s = json.loads((d / "summary.json").read_text())
    assert s["label"] == "a sanity check, not a calibration" and s["key"] == th.FROZEN["chosen"]
    assert s["holdout_unlock"] == (b_unlocked / lock.UNLOCK_FILE).read_text().splitlines() and s["git_head"] == "no-git"
    assert s["days"] == {"first": "2026-12-01", "last": "2026-12-01", "n": 1} and s["n_snapshots"] == 24
    pr = pd.read_parquet(d / "runs" / th.FROZEN["chosen"] / "probes.parquet")
    assert len(pr) and set(pr["ts"] % 3_600_000) == {0}
    assert s["inside"]["probes"] == len(pr) and s["inside"]["pooled"]["inside"] > 0  # a wide book: quotes inside
    v = pd.read_csv(d / "validation.csv")
    assert {"beat_share", "share_inside", "fill_rate_inside", "missed_flow_upper", "mid_minus_ssvi_vp"} <= set(
        v["metric"])
    mid = v[(v["metric"] == "mid_minus_ssvi_vp") & (v["group"] == "all")].iloc[0]
    assert mid["n"] > 0 and abs(mid["value"]) < 1.0  # mid at PLANTED's price: the offset is small
    assert s["books"]["gaps"] == [{"day": "2026-12-01", "n": 24, "expected": 288, "gzip_error": None, "file": True}]
    assert "fetches the books a few seconds later" in s["fetch_lag_note"]
    assert sorted(p.name for p in (out / "cache").iterdir()) == ["forward"] and not (out / "holdout").exists()
    rec = json.loads((d / "simulate.json").read_text())
    assert (rec["key"], rec["first"], rec["last"], rec["n"], rec["n_probe_times"]) == (
        th.FROZEN["chosen"], "2026-12-01", "2026-12-01", 1, 24)
    # validate alone takes simulate's range, not a fresh "yesterday"; a record its run does not match is refused
    monkeypatch.setattr(run_forward, "_yesterday", lambda: ts("2026-12-05"))
    assert run_forward.main("BTC", stages=["validate"], out=out) == 0
    assert json.loads((d / "summary.json").read_text())["days"]["last"] == "2026-12-01"
    (d / "simulate.json").write_text(json.dumps({**rec, "last": "2026-12-02", "n": 2}))
    assert run_forward.main("BTC", stages=["validate"], out=out) == 1
