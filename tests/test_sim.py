"""Event loop on the planted day (``synth.planted_day``)."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from synth import PD_DAY, PD_E2, planted_day, to_ms
from volsurface.attribution import TERMS

from optmm import sim
from optmm.attrib import DAILY_COLS
from optmm.book import RefMarker
from optmm.market import fit_for
from optmm.quote import QuoteCfg

CFG = sim.SimCfg("ssvi", h=2, kappa=1, band=1)
CFG_K0, CFG_K1 = replace(CFG, kappa=0), replace(CFG, kappa=1)
QCFG = QuoteCfg(h=2, kappa=1, Q=1.0, V_ref=(2_000.0, 2_000.0, 400.0), G_ref=1e9, pos_lim=10.0)


def ms(s: str) -> int:
    return to_ms(f"{PD_DAY.date()} {s}")


def run_planted(cfg=CFG, terminal=False, probe_ms=None, **variant) -> sim.DayResult:
    p = planted_day(**variant)
    st = sim.new_state(cfg, QCFG)
    st.book = p.seed_book()
    return sim.run_day(p.day, p.inp, cfg, QCFG, st, terminal=terminal, probe_ms=probe_ms)[1]


def test_all_outside_flat():  # pnl == 0, n_fills == 0
    r = run_planted(outside=True); assert r.daily["pnl"].iloc[0] == 0 and r.daily["n_fills"].iloc[0] == 0


def test_identity_on_sim_day():  # Task 7 identity, 1e-9
    r = run_planted()
    d = r.daily.iloc[0]
    assert abs(d["pnl"] - (d["edge_ref"] + sum(d[k] for k in TERMS) + d["settlement"] + d["basis"] - d["fee_option"]
                           - d["fee_hedge"] - d["slip_hedge"] - d["fee_delivery"])) < 1e-9
    # the planted day has what the spec's identity test needs: fills, an expiry and a hedge with P != S
    assert d["n_maker"] >= 1 and d["n_crossed"] >= 1 and d["settlement"] != 0 and d["n_hedges"] >= 1
    assert (r.hedges["P"] != r.hedges["S"]).all() and d["basis"] != 0
    assert list(r.daily.columns) == list(DAILY_COLS)


def test_skew_uses_known_inventory():  # kappa 1: order 0.5 s after a fill unskewed, 1.5 s after skewed (L = 1 s)
    p0, p1 = (run_planted(c, orders="fill_then_two").fills.price.tolist() for c in (CFG_K0, CFG_K1))
    assert len(p0) == len(p1) == 3
    assert p1[1] == p0[1] and p1[2] != p0[2]


def test_own_order_never_its_fair():  # perturb the filled order's index and mark -> same fill
    a, b = (run_planted(own_perturbed=p).fills.iloc[:1][["price", "qty", "our_side"]] for p in (False, True))
    assert a.equals(b)


def test_own_order_never_its_fair_mark_source():  # the mark source reads marks, so perturb them there too
    cfg = replace(CFG, fair="mark")
    a, b = (run_planted(cfg, own_perturbed=p).fills for p in (False, True))
    assert (a["src_fair"].iloc[:1] == "mark").all()
    assert a.iloc[:1][["price", "qty", "our_side"]].equals(b.iloc[:1][["price", "qty", "our_side"]])


def test_no_lookahead_at_hour_edge():  # wild fit at 01:00 and wild data in (t - L, t]: same fill at 01:00:00.5
    a, b = (run_planted(orders="edge", wild_edge=w).fills for w in (False, True))
    # later orders may fill against the wild fit (it is past data for them); the edge order's fill may not change
    assert len(a) == 1 and a["t_ms"].iloc[0] == b["t_ms"].iloc[0] == ms("01:00:00.5")
    assert a[["price", "qty", "our_side"]].equals(b.iloc[:1][["price", "qty", "our_side"]])


def test_hour_without_fit():  # (RF1) counted no_fair; reference holds; pnl finite
    r = run_planted(drop_fit_hour=10)
    assert r.counts["not_quoted"]["no_fair"] > 0 and r.counts["stale_ref_hours"] > 0 and np.isfinite(r.daily["pnl"].iloc[0])
    # the missing curve holds F/S too, but that is not a stale underlying
    assert r.counts["stale_und_marks"] == 0 and r.counts["no_curve_marks"] > 0


def test_order_at_0800_settles_first():  # (RF2) no ValueError; settlement booked
    r = run_planted(order_at="08:00:00.000")
    assert r.daily["settlement"].iloc[0] != 0
    assert (r.fills["t_ms"] == ms("08:00:00.000")).any()


def test_hour_edge_uses_prior_fit():  # (RF2) t = 01:00:00.5, L = 1 s -> 00:00 fit
    assert fit_for(planted_day().dm, ms("01:00:00.5") - 1000, strict=True).at == pd.Timestamp(ms("00:00"), unit="ms",
                                                                                                  tz="UTC")


def test_missing_delivery_and_perp():  # (RF3) counted; completes
    r = run_planted(no_delivery=True, no_perp=True)
    assert r.counts["no_delivery"] >= 1 and r.counts["perp_missing"] >= 1 and np.isfinite(r.daily["pnl"].iloc[0])


def test_stale_underlying_holds_ratio():  # (RF3) 10 min without prints or candles: Mark.F = S * last F/S, counted
    r = run_planted(gap_min=10)
    assert r.counts["stale_und_marks"] > 0 and np.isfinite(r.daily["pnl"].iloc[0])


def test_stale_underlying_mark_holds_last_ratio():
    p = planted_day(gap_min=10)
    book = p.seed_book()
    rm = RefMarker(p.dm)
    mk0 = rm.mark(book, ms("11:58:00"))
    mk1 = rm.mark(book, ms("12:07:00"))
    assert rm.stale_F == 1 and np.allclose(mk1.F / mk1.S, mk0.F / mk0.S, rtol=1e-12)


def test_terminal_reads_nothing_after_end():
    a, b = (run_planted(terminal=True, poison_after_end=p).daily["pnl"].iloc[0] for p in (False, True))
    assert a == b


def test_counts_and_fills_frame():
    r = run_planted()
    nq = r.counts["not_quoted"]
    assert set(nq) == {"no_fair", "stale", "T_lt_2d", "out_of_scope", "not_listed", "limit"}
    f = r.fills
    for c in ("t_ms", "oid", "tids", "our_side", "qty", "price", "px", "kind", "fee", "opt_kind", "expiry", "strike",
              "T", "S", "F", "sigma_ref", "delta_ref", "edge_ref", "fair_ref", "fair_own", "fair_mark", "vega_ref",
              "taker_total", "fitted", "src_fair", "src_und", "bucket", "k"):
        assert c in f.columns, c
    assert f["t_ms"].is_monotonic_increasing and set(f["opt_kind"]) <= {"C", "P"}
    assert f["edge_ref"].sum() == pytest.approx(r.daily["edge_ref"].iloc[0], abs=1e-9)
    assert sum(r.counts["crossed_by_bucket"].values()) == r.daily["n_crossed"].iloc[0]


def test_probes_and_multi_day_state():
    p = planted_day()
    st = sim.new_state(CFG, QCFG)
    st.book = p.seed_book()
    st, r = sim.run_day(p.day, p.inp, CFG, QCFG, st, probe_ms=[ms("06:00:00"), ms("18:00:00")])
    assert set(r.probes.columns) == {"ts", "instrument_name", "bid", "ask"} and len(r.probes) > 0
    q = r.probes.dropna()
    assert (q["bid"] < q["ask"]).all()
    # the state carries into the next day: the day's last mark is the next day's start
    assert st.acct.mk.t_ms == to_ms(PD_DAY) + 86_400_000


def test_simcfg_key():
    assert sim.SimCfg("ssvi", h=2, kappa=1, band=1).key == "BTC_ssvi_h2_k1_b1_L1_q0.5_ct_c0"
    assert sim.SimCfg("mark", 1, 3, 0.5, L_s=5, q=0, crossed="withdraw", combos=True, currency="ETH").key \
        == "ETH_mark_h1_k3_b0.5_L5_q0_cw_c1"


def test_fills_feed_markouts():  # the fills frame is markouts' input as is
    from optmm import markouts
    from optmm.market import forwards

    p = planted_day()
    r = run_planted()
    end = to_ms(PD_DAY) + 86_400_000 - 1
    d = markouts.delta(r.fills, lambda t, e: forwards(p.dm, t, e)[0], end)
    tv = markouts.theta_vol(r.fills, lambda H, row: p.dm.fits.get(H), p.day + pd.Timedelta(hours=24))
    assert np.isfinite(d["mo_d1"]).all() and np.isfinite(tv["mo_th1"]).all() and np.isfinite(tv["mo_vol1"]).all()


def test_limits_withdraw_and_count():  # a tiny bucket-2 vega limit withdraws both sides of every order
    p = planted_day()
    qc = replace(QCFG, V_ref=(2_000.0, 2_000.0, 1.0))
    st = sim.new_state(CFG, qc)
    st.book = p.seed_book()
    r = sim.run_day(p.day, p.inp, CFG, qc, st)[1]
    o = p.inp.orders
    n_b2 = int((o.expiry[o.inst] == to_ms(PD_E2)).sum())
    assert r.daily["n_fills"].iloc[0] == 0 and r.counts["not_quoted"]["limit"] == n_b2 > 0


def test_crossed_withdrawn_row():  # the crossed 05:00 order fills nothing when crossed sides are withdrawn
    a, b = run_planted(), run_planted(replace(CFG, crossed="withdraw"))
    assert a.daily["n_crossed"].iloc[0] == 1 and b.daily["n_crossed"].iloc[0] == 0
    assert b.daily["n_maker"].iloc[0] == a.daily["n_maker"].iloc[0]


def test_unfitted_expiry_keeps_a_finite_reference():  # E0 is not in any planted fit's T: theta_at, no held sigma
    r = run_planted()
    assert r.counts["held_sigma"] == 0 and np.isfinite(r.daily["pnl"].iloc[0])


def test_two_days_carry_state():  # a fill in (24:00 - L, 24:00) and a hedge due at 24:00 carry into the next day
    cfg = replace(CFG, band=0.2)
    d1 = planted_day(orders="late")
    d2 = planted_day(orders="early", seed=False, day=PD_DAY + pd.Timedelta(days=1))
    D1 = to_ms(d2.day)
    st = sim.new_state(cfg, QCFG)
    st.book = d1.seed_book()
    st, r1 = sim.run_day(d1.day, d1.inp, cfg, QCFG, st)
    t_late = ms("23:59:59.600")
    assert r1.fills["t_ms"].tolist() == [t_late] and r1.fills["qty"].iloc[0] == 1.0
    assert st.hedger.due_ms == D1  # decided at or after the late fill, due at the next day's first candle close
    st, r2 = sim.run_day(d2.day, d2.inp, cfg, QCFG, st)
    d = r2.daily.iloc[0]
    assert abs(d["pnl"] - (d["edge_ref"] + sum(d[k] for k in TERMS) + d["settlement"] + d["basis"] - d["fee_option"]
                           - d["fee_hedge"] - d["slip_hedge"] - d["fee_delivery"])) < 1e-9
    assert np.isfinite(d["pnl"]) and d["n_fills"] == 1
    assert r2.hedges["t_ms"].iloc[0] == D1  # the hedge due at 24:00 runs at the next day's start
    # the late fill rests our ask at Q - 1 = 0 until 00:00:00.600: the 00:00:00.300 order gets nothing, 00:00:00.700 fills
    assert r2.fills["t_ms"].tolist() == [D1 + 700] and r2.fills["qty"].iloc[0] == 1.0
    # known inventory across midnight: the late fill is known from t - L >= its time, through the remapped event log
    i = st.book.names.index(r1.fills["inst"].iloc[0])
    k_before, k_after = st.book.known_qty(D1 + 599, 1000)[i], st.book.known_qty(D1 + 600, 1000)[i]
    assert k_after - k_before == -1.0
    # the reference's held state carried: no fill lacked a reference, no sigma was held
    assert r2.counts["no_ref_fill"] == 0 and r2.counts["held_sigma"] == 0 and st.ratio
