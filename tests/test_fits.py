import importlib.util
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import volsurface
from pytest import approx
from volsurface import store
from volsurface.ledger import year_frac

import synth
from optmm.fits import FROZEN_CFG, HourFit, build_hour, curve, hour_fit, ssvi_iv
from optmm.lock import BLocked

H = pd.Timestamp("2025-03-03 10:00", tz="UTC")
D = H.normalize()


def ts(s):
    return pd.Timestamp(s, tz="UTC")


def load_run_design():
    p = Path(volsurface.__file__).resolve().parents[2] / "scripts" / "run_design.py"
    spec = importlib.util.spec_from_file_location("a_run_design", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def store_trade_ids(currency, lo, hi, n=3):
    """``n`` trade ids of non-block, non-combo prints in [lo, hi], spread over the window."""
    t = store.load_trades(currency, lo, hi)
    t = t[t["block_trade_id"].isna() & t["combo_id"].isna()]
    return list(t["trade_id"].astype(str).iloc[np.linspace(0, len(t) - 1, n).astype(int)])


@pytest.fixture
def two_days(store_root):
    synth.write_store(store_root, "BTC", "2025-03-02", "2025-03-03")
    return store_root


def test_build_hour_equals_A_worker(two_days, tmp_path):
    rd = load_run_design()
    rd._snapshot_worker(("BTC", H, FROZEN_CFG, tmp_path))
    a = pickle.loads((tmp_path / "hourly_w1_c5_da" / f"{H:%Y%m%dT%H}.pkl").read_bytes())
    b = build_hour("BTC", H)
    assert b.params is not None and b.T and a["curve_inputs"][2]  # a real fit with parity nodes
    assert b.params == a["snap"].fits["ssvi"] and b.T == a["snap"].T and b.curve_inputs == a["curve_inputs"]


def test_build_hour_without_perp_has_no_fit(store_root):  # A's worker: no curve inputs -> no fit
    synth.write_store(store_root, "BTC", "2025-03-03", "2025-03-03")
    for f in store_root.glob("*/candles/BTC-PERPETUAL/*.parquet"):
        f.unlink()
    b = build_hour("BTC", H)
    assert b.params is None and b.T == {} and b.curve_inputs is None


def test_leave_out_equals_deleted_rows(two_days):
    # three prints in the hour window (window and parity) and three before midnight (day proxy and the curve at D)
    ids = frozenset(store_trade_ids("BTC", H - pd.Timedelta(hours=1), H)
                    + store_trade_ids("BTC", D - pd.Timedelta(minutes=59), D - pd.Timedelta(minutes=1)))
    full = build_hour("BTC", H)
    a = build_hour("BTC", H, ids)
    assert a.params != full.params or a.curve_inputs != full.curve_inputs  # the exclusion bites
    assert synth.delete_trades(two_days, "BTC", ids) == 6
    b = build_hour("BTC", H)
    assert a.params == b.params and a.T == b.T and a.curve_inputs == b.curve_inputs
    assert a.basis_index == b.basis_index


def test_basis_index_is_last_non_block_print(two_days):
    t = store.load_trades("BTC", H - pd.Timedelta(hours=1), H)
    t = t[t["block_trade_id"].isna()].sort_values("timestamp", kind="stable")
    assert build_hour("BTC", H).basis_index == t["index_price"].iloc[-1]


def test_basis_index_looks_back_before_the_hour(two_days):  # an empty hour: the last print <= H, earlier
    lo, hi = H - pd.Timedelta(hours=2), H
    t = store.load_trades("BTC", lo, hi)
    gone = t[t["timestamp"] > int((H - pd.Timedelta(hours=1)).value // 1_000_000) - 600_000]
    synth.delete_trades(two_days, "BTC", gone["trade_id"])  # no print in [H - 1h - 10 min, H]
    left = t[~t["trade_id"].isin(gone["trade_id"]) & t["block_trade_id"].isna()].sort_values("timestamp",
                                                                                              kind="stable")
    assert len(left) and build_hour("BTC", H).basis_index == left["index_price"].iloc[-1]


def test_ssvi_iv_sticky_strike():
    fit = synth.flat_fit(H, F=101_000.0)
    e, K = synth.E0, np.array([90_000.0, 101_000.0, 120_000.0])
    F_H, T_H = 101_000.0, year_frac(synth.E0, H)
    assert curve(fit)(e) == (F_H, "future")
    assert ssvi_iv(fit, e, K) == approx(np.sqrt(fit.params.w(np.log(K / F_H), T_H) / T_H))
    assert ssvi_iv(fit, int(e.value // 1_000_000), K) == approx(ssvi_iv(fit, e, K))  # expiry in ms works too


def test_ssvi_iv_nan_without_params_or_after_expiry():
    fit = synth.flat_fit(H)
    assert np.isnan(ssvi_iv(HourFit(H, None, {}, fit.curve_inputs, 1.0), synth.E0, [100_000.0])).all()
    assert np.isnan(ssvi_iv(fit, ts("2025-03-03 08:00"), [100_000.0])).all()


def test_hour_fit_caches_and_pickles(two_days, tmp_path, monkeypatch):
    a = hour_fit("BTC", H, tmp_path)
    assert (tmp_path / "fits" / f"{H:%Y%m%dT%H}.pkl").exists() and (tmp_path / "proxy" / f"{D.date()}.pkl").exists()
    monkeypatch.setattr(store, "load_trades", lambda *a, **k: pytest.fail("store read"))
    b = hour_fit("BTC", H, tmp_path)
    assert a == b and curve(b)(synth.E0) == curve(a)(synth.E0)


def test_hour_fit_locked(b_locked, tmp_path):
    f = tmp_path / "fits" / "20251201T01.pkl"
    f.parent.mkdir(parents=True)
    f.write_bytes(pickle.dumps("must not be read"))
    with pytest.raises(BLocked):
        hour_fit("BTC", ts("2025-12-01 01:00"), tmp_path)


def test_ssvi_iv_memo_is_exact_and_read_only():
    fit = synth.flat_fit("2025-03-03 10:00")
    K = np.array([90_000.0, 100_000.0, 110_000.0])
    fresh = synth.flat_fit("2025-03-03 10:00")
    a = ssvi_iv(fit, synth.E0, K)
    b = ssvi_iv(fit, int(synth.E0.value // 1_000_000), K)  # ms key: another memo entry, the same values
    assert np.array_equal(a, ssvi_iv(fresh, synth.E0, K)) and np.array_equal(a, b)
    assert ssvi_iv(fit, synth.E0, K) is a and not a.flags.writeable
    assert np.array_equal(ssvi_iv(fit, synth.E0, K[:2]), a[:2])
    assert curve(fit)(synth.E0) == curve(fresh)(int(synth.E0.value // 1_000_000))
    assert "_iv" not in pickle.loads(pickle.dumps(fit)).__dict__


# ---------------------------------------------------------------- design amendment A: past the last fitted expiry

E_BEYOND = synth.ts("2025-06-27 08:00")  # later than flat_fit's only fitted expiry E0 (2025-03-28)


def _flat_iv(fit, e, K):
    """Hand formula: sigma_L at k * sqrt(T_L / T) on the last fitted node (F_H = 100,000 for every expiry here)."""
    T_L, T = fit.T[synth.E0], year_frac(e, fit.at)
    k = np.log(np.asarray(K, float) / 100_000.0) * np.sqrt(T_L / T)
    return np.sqrt(fit.params.w(k, T_L) / T_L)


def _last_node_fit():
    """flat_fit whose SSVI has its last theta node at E0 (as a real hour fit does): theta = 0.36 T up to T_L."""
    import dataclasses

    fit = synth.flat_fit("2025-03-03 10:00")
    T_L = fit.T[synth.E0]
    p = synth.PLANTED
    return dataclasses.replace(fit, params=type(p)({0.01: 0.0036, T_L: 0.36 * T_L}, p.rho, p.eta, p.gamma))


def test_ssvi_iv_beyond_last_fitted_expiry():
    fit = _last_node_fit()
    K = np.array([80_000.0, 100_000.0, 120_000.0])
    flat = ssvi_iv(fit, E_BEYOND, K)
    T_L, T = fit.T[synth.E0], year_frac(E_BEYOND, fit.at)
    k = np.log(K / 100_000.0) * np.sqrt(T_L / T)  # hand: the last smile at the same standardised moneyness
    assert flat == approx(np.sqrt(fit.params.w(k, T_L) / T_L), rel=1e-12)
    assert flat[1] == approx(0.6, rel=1e-12)  # theta = 0.36 T: ATM sigma 0.6 at the last node, held flat
    a_flat_theta = np.sqrt(fit.params.w(0.0, T) / T)  # A's flat theta: ATM sigma sqrt(0.36 T_L / T)
    assert a_flat_theta == approx(0.6 * np.sqrt(T_L / T)) and a_flat_theta < 0.5  # what the amendment replaces
    assert np.isnan(ssvi_iv(fit, E_BEYOND, K, beyond="nan")).all()
    inside = ssvi_iv(fit, synth.E0, K, beyond="nan")  # the fitted range is unchanged in both modes
    T0 = year_frac(synth.E0, fit.at)
    assert np.array_equal(inside, ssvi_iv(fit, synth.E0, K))
    assert inside == approx(np.sqrt(synth.PLANTED.w(np.log(K / 100_000.0), T0) / T0), rel=1e-12)


def test_refmarker_marks_beyond_with_flat_iv_and_inside_unchanged():
    from optmm.book import Book, RefMarker

    dm = synth._flat_dm()
    names = [synth.opt_name("BTC", e, 120_000.0, "C") for e in (synth.E0, E_BEYOND)]
    book = Book(names, [synth.to_ms(synth.E0), synth.to_ms(E_BEYOND)], [120_000.0, 120_000.0], ["C", "C"])
    book.qty[:] = [1.0, -2.0]
    t = synth.to_ms("2025-03-03 10:30")
    mk = RefMarker(dm).mark(book, t)
    fit = dm.fits[synth.ts("2025-03-03 10:00")]
    T0 = year_frac(synth.E0, fit.at)
    assert mk.sigma[0] == approx(np.sqrt(synth.PLANTED.w(np.log(1.2), T0) / T0), rel=1e-12)
    assert mk.sigma[1] == approx(_flat_iv(fit, E_BEYOND, [120_000.0])[0], rel=1e-12)
