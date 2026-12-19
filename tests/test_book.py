import numpy as np
import pandas as pd
import pytest
from pytest import approx
from volsurface import costs, ledger

from optmm import market
from optmm.book import Book, Hedger, HedgeExec, Mark, RefMarker, delta_coin, exec_price, risk
from optmm.quote import unit_greeks
from tests import synth
from tests.synth import E0, MIN_MS, YEAR_MS, _flat_dm, ledger_value_args, opt_name, random_books, to_ms, ts

D = ts("2025-03-03")
T0 = to_ms("2025-03-03 10:00")
E = to_ms(E0)
K = 100_000.0
INST = opt_name("BTC", E0, K, "C")


def ms(s):
    return to_ms(f"2025-03-03 {s}")


def test_delta_matches_ledger():  # random options + perp
    n = 0
    for book, mk0, mk1 in random_books(n=20, seed=0, dts=("1h", "to_expiry", "1s")):
        for mk in (mk0, mk1):
            assert delta_coin(book, mk) == approx(ledger.hedge_delta(book.position(), *ledger_value_args(book, mk)),
                                                  abs=1e-12)
        n += 1
    assert n == 20


def test_delta_at_expiry_is_intrinsic_step():
    book, mk0, mk1 = next(random_books(n=1, seed=3, dts=("to_expiry",)))
    assert (mk1.T == 0).any()
    assert delta_coin(book, mk1) == approx(ledger.hedge_delta(book.position(), *ledger_value_args(book, mk1)),
                                           abs=1e-12)


def test_known_qty_lags_L():
    b = Book(names=[INST], expiry=[E], strike=[K], kind=["C"])
    b.add_option(0, 2.0, 0.0, T0)
    assert b.known_qty(T0 + 999, 1000)[0] == 0 and b.known_qty(T0 + 1000, 1000)[0] == 2.0
    b.add_option(0, -0.5, 0.0, T0 + 5_000)
    assert b.known_qty(T0 + 5_999, 1000)[0] == 2.0 and b.known_qty(T0 + 6_000, 1000)[0] == 1.5
    assert b.qty[0] == 1.5
    with pytest.raises(ValueError):
        b.add_option(0, 1.0, 0.0, T0)


def test_add_option_moves_coin_balance_and_position():
    b = Book(names=[INST], expiry=[E], strike=[K], kind=["C"])
    b.add_option(0, -1.0, 0.01, T0)
    assert b.coin_balance == 0.01
    pos = b.position()
    assert pos.coin_balance == 0.01 and pos.options[0][1] == -1.0 and pos.options[0][0].kind == "C"
    assert b.index(INST, E, K, "C") == 0
    with pytest.raises(KeyError):
        b.index(INST, E, K + 1000, "C")


def test_next_candle_close():
    h = Hedger(1.0, 1.0, "BTC"); h.check(ms("00:10:30.5"), 1.2); assert h.due_ms == ms("00:11:00")
    h = Hedger(1.0, 1.0, "BTC"); h.check(ms("00:11:00"), 1.2); assert h.due_ms == ms("00:12:00")
    h = Hedger(1.0, 1.0, "BTC"); h.check(ms("00:11:00"), 0.9); assert h.due_ms is None
    h = Hedger(1.0, 1.0, "BTC"); h.check(ms("00:11:00"), -1.2); assert h.due_ms == ms("00:12:00")
    h.check(ms("00:11:30"), 5.0)  # a pending hedge is not pushed back
    assert h.due_ms == ms("00:12:00")


def test_size_whole_contracts():
    assert Hedger(1, 1, "BTC").size(0.33, 100_000.0) == -33_000.0
    assert Hedger(1, 1, "BTC").size(-0.33, 100_000.0) == 33_000.0
    assert Hedger(1, 1, "BTC").size(0.000123, 100_000.0) == -10.0  # 12.3 USD -> one 10 USD contract


def test_costs_as_A():
    dc, P, t = -33_000.0, 100_000.0, D
    fee, slip = Hedger(1, 1, "BTC").cost(dc, P, t)
    assert fee == approx(costs.perp_fee_usd(dc, t)) and slip == approx(costs.hedge_slippage_usd(dc / 10, "BTC", P, 1))
    assert fee > 0 and slip > 0


def mk_at(T_days, F=100_000.0, S=100_000.0, sigma=0.6, strike=K):
    T = T_days / 365
    exp = T0 + round(T * YEAR_MS)
    b = Book(names=[opt_name("BTC", pd.Timestamp(exp, unit="ms", tz="UTC"), strike, "C")], expiry=[exp],
             strike=[strike], kind=["C"])
    return b, b.make_mark(T0, S, np.array([F]), np.array([sigma]))


def test_risk_bucket():  # T = 10 d -> vega in bucket 1 only
    _, mk = mk_at(T_days=10)
    vega, gamma = risk(np.array([1.0]), mk)
    assert vega[0] == 0 and vega[2] == 0 and vega[1] != 0
    v1, g1 = unit_greeks(100_000.0, K, 10 / 365, 0.6, "C", 100_000.0)
    assert vega[1] == approx(v1) and gamma == approx(g1)
    vega, gamma = risk(np.array([-2.0]), mk)
    assert vega[1] == approx(-2 * v1) and gamma == approx(-2 * g1)


def test_risk_edges():
    for days, b in ((1.0, 0), (7.0, 0), (7.5, 1), (30.0, 1), (31.0, 2), (120.0, 2)):  # 1 d keeps its vega in 0
        _, mk = mk_at(T_days=days)
        vega, _ = risk(np.array([1.0]), mk)
        assert np.flatnonzero(vega).tolist() == [b], days
    _, mk = mk_at(T_days=0.0)
    vega, gamma = risk(np.array([1.0]), mk)
    assert not vega.any() and gamma == 0.0
    _, mk = mk_at(T_days=10)
    vega, gamma = risk(np.array([0.0]), mk)
    assert not vega.any() and gamma == 0.0


def test_risk_ignores_flat_nan_instruments():
    b, mk = mk_at(T_days=10)
    mk = Mark(mk.t_ms, mk.S, mk.F, np.array([np.nan]), mk.T, mk.K, mk.kind)
    vega, gamma = risk(np.array([0.0]), mk)
    assert not vega.any() and gamma == 0.0


def test_random_books_cycle_dts():
    seen = []
    for book, mk0, mk1 in random_books(n=6, seed=1, dts=("1s", "37min", "1h", "to_expiry")):
        assert len(mk0.F) == len(book.names) == len(mk1.sigma)
        seen.append(int(mk1.t_ms - mk0.t_ms))
    assert seen[0] == 1000 and seen[1] == 37 * MIN_MS and seen[2] == 3_600_000 and seen[3] > 0


# ---- reference marks and execution

def book_one(expiry_ms=E):
    b = Book(names=[INST], expiry=[expiry_ms], strike=[K], kind=["C"])
    b.add_option(0, 1.0, 0.0, T0)
    return b


def test_refmarker_matches_hand_values():
    dm = _flat_dm()
    b = book_one()
    rm = RefMarker(dm)
    mk = rm.mark(b, T0 + 10 * MIN_MS)
    assert mk.S == 100_000.0 and mk.F[0] == approx(100_000.0)
    assert mk.T[0] == approx((E - mk.t_ms) / YEAR_MS)
    assert mk.sigma[0] == approx(synth.planted_iv(100_000.0, K, (E - T0) / YEAR_MS), rel=1e-9)  # sticky, hour fit
    assert rm.stale_F == 0 and rm.stale_fit == 0 and rm.no_spot == 0


def test_refmarker_stale_underlying_holds_last_ratio():
    dm = _flat_dm()
    b = book_one()
    rm = RefMarker(dm)
    mk0 = rm.mark(b, T0 + 10 * MIN_MS)
    ratio = mk0.F[0] / mk0.S
    # drop everything after T0 + 20 min so the underlying goes stale (5 min without print or candle)
    keep = dm.idx_t <= T0 + 20 * MIN_MS
    dm.idx_t, dm.idx_px = dm.idx_t[keep], dm.idx_px[keep]
    dm.perp = dm.perp[dm.perp.index <= T0 + 20 * MIN_MS]
    dm.usdc = dm.usdc[dm.usdc.index <= T0 + 20 * MIN_MS]
    rm.mark(b, T0 + 21 * MIN_MS)
    assert rm.stale_F == 0
    mk2 = rm.mark(b, T0 + 40 * MIN_MS)
    assert rm.stale_F == 1 and mk2.F[0] / mk2.S == approx(ratio)


def test_refmarker_holds_stale_fit_and_counts():
    dm = _flat_dm()
    H = market.floor_hour(T0 + 30 * MIN_MS)
    dm.fits[H] = type(dm.fits[H])(at=H, params=None, T={}, curve_inputs=None, basis_index=float("nan"))
    rm = RefMarker(dm)
    mk = rm.mark(book_one(), T0 + 30 * MIN_MS)
    assert rm.stale_fit == 1 and np.isfinite(mk.sigma[0])


def test_exec_price_and_missing_perp():
    dm = _flat_dm()
    t = T0 + 5 * MIN_MS
    assert exec_price(dm, t) == 100_000.0
    dm.perp = dm.perp.drop(t - MIN_MS)  # the closing candle is absent; older closes must not be used
    assert np.isnan(exec_price(dm, t))
    assert exec_price(dm, t + MIN_MS) == 100_000.0
    dm.perp = dm.perp.iloc[0:0]
    assert np.isnan(exec_price(dm, t))


def test_exec_price_chains_into_execute():
    dm = _flat_dm()
    t = T0 + 5 * MIN_MS
    dm.perp = dm.perp.drop(t - MIN_MS)
    h = Hedger(1.0, 1.0, "BTC")
    h.due_ms = t
    ex = h.execute(0.5 * 3, 99_000.0, exec_price(dm, t), D)
    assert ex.perp_missing and ex.P == 99_000.0 and ex.t_ms == t


def test_execute_sizes_at_execution_and_clears_due():
    h = Hedger(1.0, 1.0, "BTC")
    h.check(ms("10:00:30"), 1.5)
    assert h.due_ms == ms("10:01:00")
    ex = h.execute(delta=0.33, S=100_000.0, P=100_050.0, date=D)
    assert isinstance(ex, HedgeExec) and ex.t_ms == ms("10:01:00") and ex.dc == -33_000.0
    assert ex.P == 100_050.0 and ex.S == 100_000.0 and not ex.perp_missing
    assert (ex.fee_usd, ex.slip_usd) == h.cost(-33_000.0, 100_050.0, D)
    assert h.due_ms is None
    h.check(ms("10:02:10"), 1.5)
    ex = h.execute(delta=0.0, S=100_000.0, P=float("nan"), date=D)  # decided on 1.5, delta fell back to 0
    assert ex is None and h.due_ms is None
    h.check(ms("10:03:10"), 1.5)
    ex = h.execute(delta=1.5, S=100_000.0, P=float("nan"), date=D)
    assert ex.P == 100_000.0 and ex.perp_missing


def test_refmarker_need_matches_full_mark():  # a partial mark equals the full one where asked, NaN elsewhere
    dm = _flat_dm()
    b = Book(names=[INST, opt_name("BTC", ts("2025-03-07 08:00"), 99_000.0, "P")],
             expiry=[E, to_ms("2025-03-07 08:00")], strike=[K, 99_000.0], kind=["C", "P"])
    full = RefMarker(dm).mark(b, T0 + 10 * MIN_MS)
    part = RefMarker(dm).mark(b, T0 + 10 * MIN_MS, need=np.array([True, False]))
    assert part.F[0] == full.F[0] and part.sigma[0] == full.sigma[0] and np.isnan(part.F[1])
