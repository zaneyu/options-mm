import pickle

import numpy as np
import pandas as pd
import pytest
from pytest import approx
from volsurface import costs
from volsurface.ledger import option_usd, year_frac

import synth
from optmm import fits
from optmm.fits import hour_fit, ssvi_iv
from optmm.markouts import COLS, compute, delta, leaveout_fit, lo_sampled, theta_vol
from synth import fills_df, to_ms, ts

F0, S0, K0, T0 = 101_000.0, 100_000.0, 100_000.0, to_ms("2025-03-03 10:30")
E = synth.E0
E_MS = to_ms(E)
H1, H2 = ts("2025-03-03 11:00"), ts("2025-03-03 12:00")
OID = 4006  # in the 5% leave-out sample (sha256("4006") % 20 == 0); 4242 is not
OUT = 4242


def ms(s):
    return to_ms(s)


def one_fill(t_ms, our_side=1, qty=1.0, tids=("1",), K=K0, oid=OID, **kw):
    cols = dict(t_ms=[t_ms], our_side=[our_side], qty=[qty], oid=[oid], delta_ref=[0.5], S=[S0], F=[F0],
                T=[(E_MS - t_ms) / synth.YEAR_MS], strike=[K], expiry=[E_MS], opt_kind=["C"], sigma_ref=[0.6])
    cols.update({k: [v] for k, v in kw.items()})
    f = fills_df(**cols)
    f["tids"] = [tuple(tids)]
    return f


def test_delta_markout_sign():  # long call, delta 0.5, F +1% in 5 min -> mo_d5 == 0.5 * 0.01 * S; our sell flips the sign
    F_at = lambda t: F0 * (1.01 if t > T0 else 1.0)  # noqa: E731
    end = T0 + 3_600_000
    f = lambda s: fills_df(t_ms=[T0], our_side=[s], qty=[1.0], delta_ref=[0.5], S=[S0], F=[F0])  # noqa: E731
    assert delta(f(+1), F_at, end)["mo_d5"][0] == approx(0.5 * 0.01 * F0 * S0 / F0)
    assert delta(f(-1), F_at, end)["mo_d5"][0] == approx(-0.5 * 0.01 * F0 * S0 / F0)
    assert delta(fills_df(t_ms=[T0], our_side=[-1], qty=[2.0], delta_ref=[0.5], S=[S0], F=[F0]), F_at,
                 end)["mo_d5"][0] == approx(-2 * 0.5 * 0.01 * F0 * S0 / F0)  # signed size: qty enters


def test_delta_nan_past_end_and_per_expiry():
    seen = []

    def F_at(t, e):
        seen.append((t.tolist(), e.tolist()))
        return F0 + 10.0

    m = delta(one_fill(T0), F_at, end_ms=T0 + 5 * 60_000)
    assert m["mo_d1"][0] == approx(0.5 * 10.0 * S0 / F0) and m["mo_d5"][0] == approx(0.5 * 10.0 * S0 / F0)
    assert np.isnan(m["mo_d60"][0]) and m.attrs["truncated"] == 1
    assert seen[0][1] == [E_MS] and len(seen) == 2  # the horizon past the end is never looked up


def theta_case(side=1):
    t = T0
    f = one_fill(t, our_side=side)
    H1_ = ts("2025-03-03 11:00")
    T_t = float(f["T"][0])
    T_H1 = year_frac(E, H1_)
    return f, (lambda H, row: None), T_t, T_H1, 0.6


def test_theta_constant_sigma():  # our long call decays at constant sigma; the sell is the mirror image
    f, fit_at, T_t, T_H1, sig = theta_case()
    m = theta_vol(f, fit_at, end_H=ts("2025-03-03 23:00"))
    want = (option_usd(F0, K0, T_H1, sig, "C") - option_usd(F0, K0, T_t, sig, "C")) * S0 / F0
    assert m["mo_th1"][0] == approx(want) and m["mo_th1"][0] < 0
    assert np.isnan(m["mo_vol1"][0])  # no fit
    fs, *_ = theta_case(side=-1)
    assert theta_vol(fs, fit_at, ts("2025-03-03 23:00"))["mo_th1"][0] == approx(-want)


def test_vol_markout_uses_fit_at_hour_and_sign():
    T_H1, sig = year_frac(E, H1), 0.5  # PLANTED's ATM vol is 0.6: the fit differs from sigma_ref
    fit = synth.flat_fit(H1)
    asked = []

    def fit_at(H, row):
        asked.append((H, row.oid))
        return fit

    for side in (+1, -1):
        f = one_fill(T0, our_side=side, sigma_ref=sig)
        m = theta_vol(f, fit_at, ts("2025-03-03 23:00"))
        s_lo = float(ssvi_iv(fit, E, [K0])[0])
        want = side * (option_usd(F0, K0, T_H1, s_lo, "C") - option_usd(F0, K0, T_H1, sig, "C")) * S0 / F0
        assert m["mo_vol1"][0] == approx(want) and want != 0
    assert asked[0] == (H1, OID) and asked[1] == (H2, OID)


def test_theta_vol_truncated_at_end_h_and_not_looked_up():
    asked = []
    f = one_fill(ms("2025-03-03 22:30"))
    m = theta_vol(f, lambda H, row: asked.append(H), end_H=ts("2025-03-03 23:00"))
    assert not np.isnan(m["mo_th1"][0]) and np.isnan(m["mo_th2"][0]) and np.isnan(m["mo_vol2"][0])
    assert m.attrs["truncated"] == 1 and asked == [ts("2025-03-03 23:00")]


def test_option_kind_must_be_c_or_p():
    f = one_fill(T0).drop(columns="opt_kind")  # fills_df's kind is "maker"
    with pytest.raises(ValueError, match="opt_kind"):
        theta_vol(f, lambda H, row: None, ts("2025-03-03 23:00"))


@pytest.fixture
def two_days(store_root):
    synth.write_store(store_root, "BTC", "2025-03-02", "2025-03-03")
    return store_root


def off_surface(root, n=8):
    """Make ``n`` prints of 10:00-11:00 on 03-03 wild (price and iv x2.5); returns (ids, name of the first)."""
    f = next(root.glob("*/trades/BTC/option/2025-03-03.parquet"))
    df = pd.read_parquet(f)
    lo, hi = ms("2025-03-03 10:00"), ms("2025-03-03 11:00")
    ok = df["block_trade_id"].isna() & df["combo_id"].isna() & df["timestamp"].between(lo, hi)
    pick = df.index[ok][np.linspace(0, ok.sum() - 1, n).astype(int)]
    df.loc[pick, ["price", "iv"]] *= 2.5
    df.to_parquet(f, index=False)
    return list(df.loc[pick, "trade_id"].astype(str)), df.loc[pick[0], "instrument_name"]


def test_leaveout_wild_order_moves_h1_and_mo_vol1_uses_it(two_days, tmp_path):
    ids, _ = off_surface(two_days)
    fit_lo = leaveout_fit("BTC", H1, OID, ids, T0, tmp_path)
    assert fit_lo.params != hour_fit("BTC", H1, tmp_path).params
    assert (tmp_path / "leaveout" / f"20250303T11_{OID}.pkl").exists()
    f = one_fill(T0, tids=ids)
    m = compute(f, "BTC", tmp_path, "design", leaveout=True)
    s_lo = float(ssvi_iv(fit_lo, E, [K0])[0])
    want = (option_usd(F0, K0, year_frac(E, H1), s_lo, "C") - option_usd(F0, K0, year_frac(E, H1), 0.6, "C")) * S0 / F0
    assert m["mo_vol1"][0] == approx(want) and set(COLS) <= set(m.columns) and m.attrs["truncated"] == 0
    # without leave-out the wild prints stay in the reference, so the vol markout differs
    m0 = compute(f, "BTC", tmp_path, "design", leaveout=False)
    assert m0["mo_vol1"][0] != approx(m["mo_vol1"][0])
    assert m0["mo_th1"][0] == approx(m["mo_th1"][0]) and m0["mo_d5"][0] == approx(m["mo_d5"][0])


def test_h2_reuses_normal_fit(two_days, tmp_path):  # fill 10:30: H2 = 12:00 is hour_fit, no file written
    fit = leaveout_fit("BTC", H2, OID, ("1",), ms("2025-03-03 10:30"), tmp_path)
    assert fit.params == hour_fit("BTC", H2, tmp_path).params and not (tmp_path / "leaveout").exists()


def test_late_fill_refits_next_day(two_days, tmp_path):  # fill 23:30: H1 and H2 (next day, via proxy) are refits
    synth.write_store(two_days, "BTC", "2025-03-04", "2025-03-04")
    for H in ("2025-03-04 00:00", "2025-03-04 01:00"):
        leaveout_fit("BTC", ts(H), OID, ("1",), ms("2025-03-03 23:30"), tmp_path)
    assert sorted(p.name for p in (tmp_path / "leaveout").glob("*.pkl")) == [f"20250304T00_{OID}.pkl",
                                                                           f"20250304T01_{OID}.pkl"]


def test_fill_on_the_hour_refits_next_hour(two_days, tmp_path):  # closed parity window
    leaveout_fit("BTC", ts("2025-03-03 11:00"), OID, ("1",), ms("2025-03-03 10:00:00.000"), tmp_path)
    assert (tmp_path / "leaveout" / f"20250303T11_{OID}.pkl").exists()
    leaveout_fit("BTC", ts("2025-03-03 11:00"), OID + 1, ("1",), ms("2025-03-03 09:59:59.999"), tmp_path)
    assert not (tmp_path / "leaveout" / f"20250303T11_{OID + 1}.pkl").exists()  # just outside


def test_leaveout_cache_is_read_back(two_days, tmp_path, monkeypatch):
    a = leaveout_fit("BTC", H1, OID, ("1",), T0, tmp_path)
    monkeypatch.setattr(fits, "build_hour", lambda *a, **k: pytest.fail("rebuilt"))
    assert leaveout_fit("BTC", H1, OID, ("1",), T0, tmp_path) == a


def test_same_day_order_reuses_cached_day_proxy_and_equals_uncached(two_days, tmp_path, monkeypatch):
    ids = fits.store.load_trades("BTC", ts("2025-03-03 10:30"), ts("2025-03-03 10:40"))["trade_id"].astype(str)[:3]
    ids = frozenset(ids)
    hour_fit("BTC", H1, tmp_path)  # writes the day's proxy
    calls = []
    real = costs.spread_proxy
    monkeypatch.setattr(costs, "spread_proxy", lambda *a, **k: calls.append(1) or real(*a, **k))
    cached = fits.build_hour("BTC", H1, ids, tmp_path)
    assert calls == []  # the proxy is not recomputed for an order of the day itself
    assert cached.params == fits.build_hour("BTC", H1, ids).params and calls  # uncached path recomputes, same fit
    prev = frozenset(fits.store.load_trades("BTC", ts("2025-03-02 12:00"), ts("2025-03-02 12:30"))["trade_id"]
                     .astype(str)[:3])
    calls.clear()
    fits.build_hour("BTC", H1, prev, tmp_path)
    assert calls  # an order of the previous day sits in the proxy's inputs: recomputed


def test_truncated_at_split_end(store_root, tmp_path):  # fill 23:30, terminal day -> mo_d60 NaN, counted
    synth.write_store(store_root, "BTC", "2025-11-29", "2025-11-30")
    t = ms("2025-11-30 23:30")
    f = one_fill(t, expiry=to_ms("2025-12-05 08:00"))
    m = compute(f, "BTC", tmp_path, "design", leaveout=False)
    assert np.isnan(m["mo_d60"][0]) and not np.isnan(m["mo_d5"][0]) and m.attrs["truncated"] == 1
    assert np.isnan(m["mo_th1"][0]) and np.isnan(m["mo_vol2"][0])  # H1 = 12-01 00:00 is past the last fit, never read


def test_compute_locked_holdout(b_locked, tmp_path):
    from optmm.lock import BLocked
    f = one_fill(ms("2025-12-01 10:30"))
    with pytest.raises(BLocked):
        compute(f, "BTC", tmp_path, "holdout", leaveout=False)


def test_compute_empty(tmp_path):
    assert compute(one_fill(T0).iloc[:0], "BTC", tmp_path, "design", True).attrs["truncated"] == 0


def test_pickle_roundtrip_of_leaveout_fit(two_days, tmp_path):
    a = leaveout_fit("BTC", H1, OID, ("1",), T0, tmp_path)
    b = pickle.loads((tmp_path / "leaveout" / f"20250303T11_{OID}.pkl").read_bytes())
    assert a.params == b.params


# ---------------------------------------------------------------- design amendment C: the 5% leave-out sample

def test_lo_sample_is_the_fixed_hash_of_the_order_id():
    import hashlib

    ids = range(100_000, 104_000)
    want = [int(hashlib.sha256(str(o).encode()).hexdigest(), 16) % 20 == 0 for o in ids]
    assert [lo_sampled(o) for o in ids] == want and [lo_sampled(np.int64(o)) for o in ids] == want
    assert 0.04 < np.mean(want) < 0.06
    assert lo_sampled(OID) and not lo_sampled(OUT)


def test_non_sampled_fill_has_nan_leaveout_columns(two_days, tmp_path):
    f = pd.concat([one_fill(T0, oid=OID), one_fill(T0 + 60_000, oid=OUT)], ignore_index=True)
    m = compute(f, "BTC", tmp_path, "design", leaveout=True)
    assert m["lo_sampled"].tolist() == [True, False]
    lo = ["mo_th1", "mo_th2", "mo_vol1", "mo_vol2"]
    assert np.isfinite(m.loc[0, lo].to_numpy(float)).all() and np.isnan(m.loc[1, lo].to_numpy(float)).all()
    assert np.isfinite(m[["mo_d1", "mo_d5", "mo_d60"]].to_numpy(float)).all()  # delta markouts on every fill
    assert sorted(p.name for p in (tmp_path / "leaveout").glob("*.pkl")) == [f"20250303T11_{OID}.pkl"]
    m0 = compute(f, "BTC", tmp_path, "design", leaveout=False)  # no sample without leave-out
    assert "lo_sampled" not in m0.columns and np.isfinite(m0[lo].to_numpy(float)).all()
    assert m0.loc[0, "mo_th1"] == approx(m.loc[0, "mo_th1"])
