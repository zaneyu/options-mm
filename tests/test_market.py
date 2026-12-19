import numpy as np
import pandas as pd
import pytest
from pytest import approx
from volsurface import store

import synth
from optmm.fits import HourFit
from optmm.lock import BLocked
from optmm.market import fit_for, fwd_at, load_day, spot_at


def ts(s):
    return pd.Timestamp(s, tz="UTC")


def test_fwd_index_basis():  # "index"
    dm, t, r = synth.planted_dm(30_000, 30_000)
    F, src = fwd_at(dm, t, [r.E])
    assert src == "index" and F[0] == approx(r.F_H * r.idx / r.basis)


def test_fwd_index_at_60s():  # the 60 s boundary is still the index
    dm, t, r = synth.planted_dm(60_000, 30_000)
    assert fwd_at(dm, t, [r.E])[1] == "index"


def test_fwd_perp_after_60s():  # "perp"
    dm, t, r = synth.planted_dm(90_000, 30_000)
    F, src = fwd_at(dm, t, [r.E])
    assert src == "perp" and F[0] == approx(r.F_H * r.perp_t / r.perp_H)


def test_fwd_perp_with_old_print_and_fresh_candle():
    dm, t, r = synth.planted_dm(400_000, 30_000)
    F, src = fwd_at(dm, t, [r.E])
    assert src == "perp" and F[0] == approx(r.F_H * r.perp_t / r.perp_H)


def test_fwd_stale_after_300s():  # NaN, "stale"
    dm, t, r = synth.planted_dm(400_000, 400_000)
    F, src = fwd_at(dm, t, [r.E])
    assert src == "stale" and np.isnan(F[0])


def test_fwd_without_fit_is_stale():
    dm, t, r = synth.planted_dm(30_000, 30_000)
    dm.fits.clear()
    F, src = fwd_at(dm, t, [r.E])
    assert src == "stale" and np.isnan(F[0])


def test_fwd_without_index_prints():  # a day with no option prints: perp while candles are fresh, then stale
    dm, t, r = synth.planted_dm(30_000, 30_000)
    dm.idx_t, dm.idx_px = np.zeros(0, np.int64), np.zeros(0)
    F, src = fwd_at(dm, t, [r.E])
    assert src == "perp" and F[0] == approx(r.F_H * r.perp_t / r.perp_H)
    dm, t, r = synth.planted_dm(30_000, 400_000)
    dm.idx_t, dm.idx_px = np.zeros(0, np.int64), np.zeros(0)
    F, src = fwd_at(dm, t, [r.E])
    assert src == "stale" and np.isnan(F[0])


def test_fit_for_strict_and_walk_back():
    dm = synth._flat_dm()
    H10, H11 = ts("2025-03-03 10:00"), ts("2025-03-03 11:00")
    t = int(H11.value // 1_000_000) + 1_500
    assert fit_for(dm, t, strict=True).at == H11 and fit_for(dm, t - 2_000, strict=True).at == H10
    dm.fits[H11] = HourFit(H11, None, {}, None, float("nan"))
    assert fit_for(dm, t, strict=True) is None and fit_for(dm, t, strict=False).at == H10


def test_spot_at():
    dm, t, r = synth.planted_dm(30_000, 30_000)
    assert spot_at(dm, t) == r.idx
    dm, t, r = synth.planted_dm(90_000, 30_000)  # index print too old: the USDC close
    assert spot_at(dm, t) == r.perp_t


def test_load_day(store_root, tmp_path):
    synth.write_store(store_root, "BTC", "2025-03-02", "2025-03-04")
    day = ts("2025-03-03")
    dm = load_day("BTC", day, tmp_path)
    assert sorted(dm.fits) == [day + pd.Timedelta(hours=h) for h in range(-1, 25)]
    tr = store.load_trades("BTC", day - pd.Timedelta(hours=2), day + pd.Timedelta(days=1, milliseconds=-1))
    tr = tr[tr["block_trade_id"].isna()]
    assert len(dm.idx_t) == len(tr) and np.all(np.diff(dm.idx_t) >= 0)
    assert dm.perp.index[0] == int((day - pd.Timedelta(hours=2)).value // 1_000_000)
    assert sorted(load_day("BTC", day, tmp_path, terminal=True).fits)[-1] == day + pd.Timedelta(hours=23)


def test_load_day_locked(b_locked, tmp_path, monkeypatch):
    monkeypatch.setattr(store, "load_trades", lambda *a, **k: pytest.fail("store read"))
    with pytest.raises(BLocked):
        load_day("BTC", ts("2025-12-01"), tmp_path)
    with pytest.raises(BLocked):  # the last design day needs the 2025-12-01 00:00 fit unless terminal
        load_day("BTC", ts("2025-11-30"), tmp_path)


def test_forwards_perp_cache_matches_A_and_follows_a_new_series():
    from volsurface import snapshot

    from optmm import market

    dm = synth._flat_dm()
    rng = np.random.default_rng(1)
    dm.perp = dm.perp * (1 + 0.01 * rng.normal(size=len(dm.perp)))
    t = synth.to_ms(synth.DAY0) + rng.integers(-synth.HOUR_MS, 24 * synth.HOUR_MS, 200)
    ends, close = market._perp_arrays(dm)
    j = np.searchsorted(ends, t, side="right") - 1
    assert np.array_equal(np.where(j >= 0, close[np.clip(j, 0, None)], np.nan), snapshot.perp_at(dm.perp, t),
                          equal_nan=True)
    dm.perp = dm.perp.iloc[::2] * 1.1  # a new Series: the cache must not serve the old one
    assert np.array_equal(market._perp_arrays(dm)[1], dm.perp.to_numpy())
