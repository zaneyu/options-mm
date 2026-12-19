import ast
import inspect

import numpy as np
import pandas as pd
from pytest import approx
from volsurface import black76

import synth
from optmm import config, fair, flow, market
from optmm.fair import mark_book, quote_inputs
from optmm.fits import ssvi_iv


def world_orders():
    """mark_case's flat world with four orders: a call 5 min after the mark print; a put far out of the money
    (|k| = 0.51, no mark); the call at 11:00:00.5 (t - L just before 11:00); the call 1 h + 2 s after the mark
    print (mark too old). The mark book holds the one mark at P0 (PLANTED's price)."""
    name = synth.mark_case(age_min=5)[0].names[0]
    K, F0 = 105_000.0, 100_000.0
    T_p = (synth.to_ms(synth.E0) - synth.P0) / synth.YEAR_MS
    m = float(black76.price_coin(F0, K, T_p, synth.planted_iv(F0, K, T_p), "C"))
    put = synth.opt_name("BTC", synth.E0, 60_000.0, "P")
    t = [synth.P0 + 300_000, synth.P0 + 400_000, synth.to_ms("2025-03-03 11:00:00.500"), synth.P0 + 3_602_000]
    rows = [(name, "buy", t[0], "10", 0.03, 0.5, F0), (put, "buy", t[1], "11", 0.001, 0.5, F0),
            (name, "sell", t[2], "12", 0.03, 0.5, F0), (name, "buy", t[3], "13", 0.03, 0.5, F0)]
    orders = flow.build_orders(synth._prints(rows))
    dm = synth._flat_dm()
    mb = fair.mark_book(synth._prints([(name, "sell", synth.P0, "1", m, m, F0)]), dm, names=orders.names)
    return orders, dm, mb, rows


def one_order_worlds():
    """world_orders split into four single-order worlds (wild data in one order's (t - L, t] is ordinary past data
    for a later order, so ``with_wild_data`` takes one order at a time)."""
    _, dm, mb, rows = world_orders()
    for r in rows:
        yield flow.build_orders(synth._prints([r])), dm, mb


def test_quote_inputs_ignore_after_t_minus_L():  # wild prints and candles in (t-L, t] change nothing
    for o, dm, mb in one_order_worlds():
        lst = np.ones(len(o.t_ms), bool)
        for source in ("ssvi", "mark"):
            a = quote_inputs(o, dm, mb, source, 1000, lst)
            b = quote_inputs(o, *synth.with_wild_data(dm, mb, o, 1000), source, 1000, lst)
            assert np.isfinite(a.F).all() and np.isfinite(a.sigma).all()
            assert np.array_equal(a.F, b.F, equal_nan=True) and np.array_equal(a.sigma, b.sigma, equal_nan=True)
            assert list(a.src_fair) == list(b.src_fair) and list(a.src_und) == list(b.src_und)


def test_wild_data_would_be_seen_at_L0():  # each wild set is visible to a zero-latency quote: the test above bites
    for o, dm, mb in one_order_worlds():
        lst = np.ones(len(o.t_ms), bool)
        for source in ("ssvi", "mark"):
            a = quote_inputs(o, dm, mb, source, 0, lst)
            b = quote_inputs(o, *synth.with_wild_data(dm, mb, o, 1000), source, 0, lst)
            assert a.F[0] != b.F[0]
            # mark sees the wild mark IV; ssvi (sticky strike) moves only when an hour edge lies in (t - L, t]
            if source == "mark" or (o.t_ms[0] - 1000) // 3_600_000 != o.t_ms[0] // 3_600_000:
                assert a.sigma[0] != b.sigma[0]


def test_quote_inputs_fields():
    o, dm, mb, _ = world_orders()
    lst = np.array([True, True, True, False])
    q = quote_inputs(o, dm, mb, "mark", 1000, lst)
    i = o.inst
    assert [o.kind[j] for j in i] == ["C", "P", "C", "C"]
    T = (o.expiry[i] - o.t_ms) / synth.YEAR_MS
    assert np.array_equal(q.t_q, o.t_ms - 1000) and q.T == approx(T)
    assert q.F == approx(np.full(4, 100_000.0)) and q.k == approx(np.log(o.strike[i] / 100_000.0))
    assert list(q.bucket) == [config.bucket(x) for x in T] and q.fitted.all()
    assert list(q.src_und) == ["index"] * 4
    assert list(q.src_fair) == ["mark", "mark_fallback", "mark", "mark_fallback"]
    assert list(q.in_scope) == [True, False, True, False]  # |k| = 0.51; not listed
    assert q.sigma[0] == approx(synth.planted_sigma(o, 0), abs=1e-8) and q.sigma[2] == q.sigma[0]
    fit = market.fit_for(dm, int(q.t_q[2]), strict=True)
    assert fit.at == pd.Timestamp("2025-03-03 10:00", tz="UTC")  # t - L = 10:59:59.5 uses the 10:00 fit
    s = quote_inputs(o, dm, mb, "ssvi", 1000, lst)
    assert s.sigma[2] == approx(ssvi_iv(fit, synth.E0, [o.strike[i[2]]])[0]) and list(s.src_fair) == ["ssvi"] * 4
    assert q.sigma[1] == s.sigma[1] and q.sigma[3] == s.sigma[3]


def test_ssvi_needs_its_own_hour():  # the H_q fit without params pauses ssvi quoting (no walk-back)
    o, dm, mb, _ = world_orders()
    H = pd.Timestamp("2025-03-03 10:00", tz="UTC")
    dm.fits[H] = synth.HourFit(H, None, {}, dm.fits[H].curve_inputs, dm.fits[H].basis_index)
    q = quote_inputs(o, dm, mb, "ssvi", 1000, np.ones(4, bool))
    assert q.src_fair[0] == "none" and np.isnan(q.sigma[0]) and not q.fitted[0] and np.isfinite(q.F[0])


def test_old_mark_falls_back():  # 61 min -> "mark_fallback", sigma == ssvi
    o, dm, mb = synth.mark_case(age_min=61)
    def qi(s):
        return quote_inputs(o, dm, mb, s, 1000, np.ones(len(o.t_ms), bool))
    assert qi("mark").src_fair[0] == "mark_fallback" and qi("mark").sigma[0] == approx(qi("ssvi").sigma[0])


def test_mark_at_60_min_is_used():
    o, dm, mb = synth.mark_case(age_min=60 + 1 / 60)  # t - L is exactly 60 min after the print
    q = quote_inputs(o, dm, mb, "mark", 1000, np.ones(len(o.t_ms), bool))
    assert q.src_fair[0] == "mark" and q.sigma[0] == approx(synth.planted_sigma(o, 0), abs=1e-8)


def test_mark_below_intrinsic_falls_back():  # (RF4)
    o, dm, mb = synth.mark_case(age_min=5, mark_coin=0.0)
    def qi(s):
        return quote_inputs(o, dm, mb, s, 1000, np.ones(len(o.t_ms), bool))
    assert qi("mark").src_fair[0] == "mark_fallback" and qi("mark").sigma[0] == approx(qi("ssvi").sigma[0])
    o, dm, mb = synth.mark_case(age_min=5, mark_coin=0.04, itm_call=True)  # below the ITM call's intrinsic 0.05
    assert np.isnan(mb.sigma[o.inst[0]][-1]) and qi("mark").src_fair[0] == "mark_fallback"


def test_mark_iv_otm_leg():  # ITM call's mark recovers PLANTED sigma at K, 1e-8
    o, dm, mb = synth.mark_case(age_min=5, itm_call=True)
    assert mb.sigma[o.inst[0]][-1] == approx(synth.planted_sigma(o, 0), abs=1e-8)


def test_mark_book_uses_forward_at_print_time():  # the forward follows the index at the print's own time
    o, dm, _ = synth.mark_case(age_min=5)
    dm.idx_px = np.where(dm.idx_t > synth.P0 - 30_000, 101_000.0, dm.idx_px)  # the 10:00 basis stays 100,000
    H = pd.Timestamp("2025-03-03 10:00", tz="UTC")
    name, K = o.names[0], float(o.strike[0])
    T_p = (int(o.expiry[0]) - synth.P0) / synth.YEAR_MS
    F_p = market.fwd_at(dm, synth.P0, [synth.E0])[0][0]
    assert F_p == approx(100_000.0 * 101_000.0 / dm.fits[H].basis_index)
    m = float(black76.price_coin(F_p, K, T_p, 0.55, "C"))
    mb = mark_book(synth._prints([(name, "sell", synth.P0, "1", m, m, 1.0)]), dm, names=o.names)
    assert mb.sigma[0][-1] == approx(0.55, abs=1e-8)


def test_fair_never_reads_iv():  # the anti-goal pin: no `iv` name or "iv" key anywhere in fair or market
    for mod in (fair, market):
        tree = ast.parse(inspect.getsource(mod))
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        strs = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
        attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        assert "iv" not in names and "iv" not in strs and "iv" not in attrs


def test_no_ssvi_fair_past_the_last_fitted_expiry():  # design amendment A: not quoted, and no ssvi fallback for mark
    e_b = synth.ts("2025-06-27 08:00")
    name = synth.opt_name("BTC", e_b, 100_000.0, "C")
    inside = synth.opt_name("BTC", synth.E0, 100_000.0, "C")
    t = synth.to_ms("2025-03-03 10:30")
    o = flow.build_orders(synth._prints([(name, "buy", t, "21", 0.05, 0.05, 100_000.0),
                                         (inside, "buy", t + 1000, "22", 0.03, 0.03, 100_000.0)]))
    dm = synth._flat_dm()
    mb = fair.mark_book(synth._prints([]).astype({"timestamp": np.int64}), dm, names=o.names)
    lst = np.ones(len(o.t_ms), bool)
    for source in ("ssvi", "mark"):
        q = quote_inputs(o, dm, mb, source, 1000, lst)
        j = int(np.flatnonzero(np.array(o.names)[o.inst] == name)[0])
        assert np.isnan(q.sigma[j]) and q.src_fair[j] == "none" and not q.fitted[j]
        i = 1 - j
        assert np.isfinite(q.sigma[i]) and q.src_fair[i] == ("ssvi" if source == "ssvi" else "mark_fallback")
