import math

import numpy as np
import pandas as pd
import pytest
from pytest import approx
from volsurface import attribution, black76, costs, ledger
from volsurface.attribution import TERMS

from optmm.attrib import DAILY_COLS, Accountant, step_vec, value
from optmm.book import Book, Hedger, HedgeExec, delta_coin
from optmm.config import option_maker_fee_coin
from optmm.fill import Fill
from synth import BASIS, HOUR_MS, YEAR_MS, ledger_value_args, opt_name, planted_iv, random_books, to_ms, ts

DAY = ts("2025-03-07")  # a Friday: the 08:00 expiry pays the delivery fee
E_CALL = to_ms("2025-03-07 08:00")
E_PUT = to_ms("2025-03-28 08:00")
T_START = to_ms(DAY)
T_END = T_START + 24 * HOUR_MS
T_FILL1 = to_ms("2025-03-07 00:10")
T_FILL2 = to_ms("2025-03-07 00:40")
T1 = to_ms("2025-03-07 00:41")


def spot(t_ms):
    h = (t_ms - T_START) / HOUR_MS
    return 100_000.0 * (1 + 0.01 * math.sin(h / 3.0) + 0.002 * h / 24)


S = spot(T1)


def ledger_args(book, mk0, mk1):
    """``attribution.step`` arguments after ``pos``; a position at T1 <= 0 keeps sigma0 (ds = 0)."""
    S0, F0, iv0, t0 = ledger_value_args(book, mk0)
    mk1 = book.make_mark(mk1.t_ms, mk1.S, mk1.F, np.where(mk1.T > 0, mk1.sigma, mk0.sigma))
    S1, F1, iv1, _ = ledger_value_args(book, mk1)
    return S0, S1, (lambda e: F0(e, S0)), (lambda e: F1(e, S1)), iv0, iv1, pd.Timedelta(mk1.t_ms - mk0.t_ms,
                                                                                         unit="ms"), t0


def planted_book():
    """A long ITM call expiring 08:00, two short puts, a flat call (bought at 00:10), coin and a short perp."""
    exp = np.array([E_CALL, E_PUT, E_PUT, E_PUT], dtype=np.int64)
    K = np.array([98_000.0, 95_000.0, 100_000.0, 105_000.0])
    kind = np.array(["C", "P", "P", "C"])
    names = [opt_name("BTC", pd.Timestamp(e, unit="ms", tz="UTC"), k, c) for e, k, c in zip(exp, K, kind, strict=True)]
    book = Book(names, exp, K, kind)
    t_prior = T_START - 24 * HOUR_MS
    for i, q in ((0, 2.0), (1, -3.0), (2, -1.0)):
        book.add_option(i, q, 0.0, t_prior)
    book.coin_balance = 0.5
    book.perp_contracts = -20_000.0
    book.perp_entry = 99_500.0
    return book


def mark(book, t_ms):
    """The reference mark: F = S exp(b T); sigma = PLANTED's IV plus a bump that jumps each hour (the hour's fit);
    expired instruments get sigma 0, as ``RefMarker``."""
    S_t = spot(t_ms)
    T = np.maximum((book.expiry - t_ms) / YEAR_MS, 0.0)
    F = S_t * np.exp(BASIS * T)
    hour = (t_ms - T_START) // HOUR_MS
    sig = planted_iv(F, book.strike, np.maximum(T, 1e-6)) + 0.004 * ((hour % 3) - 1)
    return book.make_mark(t_ms, S_t, F, np.where(T > 0, sig, 0.0))


def fair_coin(mk, i):
    return black76.price_coin(mk.F[i], mk.K[i], mk.T[i], mk.sigma[i], mk.kind[i])


def planted_accountant():
    book = planted_book()
    acc = Accountant(book, mark(book, T_START))
    return acc, mark(book, T1)


def planted_identity_row():
    """The planted day: fills at 00:10 (maker buy) and 00:40 (crossed sell), a hedge at 00:41 at P = 1.001 S,
    hourly steps, the 08:00 call settled at D != F, closed at 24:00. Returns the row and ``ledger.value_usd`` at the
    start and the end (independent of ``attrib.value``)."""
    book = planted_book()
    mk = mark(book, T_START)
    v_start = ledger.value_usd(book.position(), *ledger_value_args(book, mk))
    acc = Accountant(book, mk)
    mk = mark(book, T_FILL1)
    price = fair_coin(mk, 3) - 0.0005
    f1 = Fill(T_FILL1, 1, 3, +1, 1.5, price, "maker", option_maker_fee_coin(1.5, price, DAY), ("1",))
    acc.fill(f1, mk, fair_coin(mk, 3))
    mk = mark(book, T_FILL2)
    price = fair_coin(mk, 2) - 0.0003
    f2 = Fill(T_FILL2, 2, 2, -1, 0.7, price, "crossed", costs.option_fee_coin(0.7, price, DAY), ("2",))
    acc.fill(f2, mk, fair_coin(mk, 2))
    mk = mark(book, T1)
    hedger = Hedger(0.5, 1.0, "BTC")
    hedger.due_ms = T1
    ex = hedger.execute(delta_coin(book, mk), mk.S, 1.001 * mk.S, DAY)
    assert ex is not None and ex.dc != 0
    acc.hedge(ex, mk)
    for t in range(T_START + HOUR_MS, T_END, HOUR_MS):
        mk = mark(book, t)
        acc.advance(mk)
        if t == E_CALL:
            acc.settle(E_CALL, mk.F[0] * 1.003, mk)  # D != F
    mk = mark(book, T_END)
    r = acc.close_day(mk, 12.5)
    v_end = ledger.value_usd(book.position(), *ledger_value_args(book, mk))
    return r, v_start, v_end


def expired_book():
    book, _, mk1 = next(random_books(n=1, seed=3, dts=("to_expiry",)))
    return book, mk1, book.make_mark(mk1.t_ms + HOUR_MS, mk1.S, mk1.F, mk1.sigma)


def test_step_vec_matches_step():
    for book, mk0, mk1 in random_books(n=200, seed=0, dts=("1s", "37min", "1h", "to_expiry")):
        a, b = step_vec(book, mk0, mk1), attribution.step(book.position(), *ledger_args(book, mk0, mk1))
        assert all(abs(a[k] - b[k]) < 1e-9 for k in (*TERMS, "total"))


def test_value_matches_ledger():
    for book, mk0, _ in random_books(n=20, seed=1, dts=("1h",)):
        assert value(book, mk0) == approx(ledger.value_usd(book.position(), *ledger_value_args(book, mk0)), abs=1e-9)


def test_identity_planted_day():  # call expiring 08:00 + short puts; fills 00:10, 00:40; hedge 00:41 at P = 1.001 S
    r, V_START, V_END = planted_identity_row()
    assert list(r) == list(DAILY_COLS)
    parts = (r["edge_ref"] + sum(r[k] for k in TERMS) + r["settlement"] + r["basis"] - r["fee_option"]
             - r["fee_hedge"] - r["slip_hedge"] - r["fee_delivery"])
    assert abs(r["pnl"] - parts) < 1e-9 and abs(r["pnl"] - (V_END - V_START)) < 1e-9
    assert (r["n_fills"], r["n_maker"], r["n_crossed"], r["n_hedges"]) == (2, 1, 1, 1)
    assert r["settlement"] != 0 and r["basis"] != 0 and r["fee_delivery"] > 0 and r["funding"] == 12.5
    assert r["day"] == DAY


def test_hedge_basis():  # basis == dc * (S / P - 1)
    acc, mk = planted_accountant()
    acc.hedge(HedgeExec(T1, 33_000.0, 1.001 * S, S, 0.0, 0.0, False), mk)
    assert acc.close_day(mk, 0.0)["basis"] == approx(33_000.0 * (S / (1.001 * S) - 1))


def test_unsettled_expiry_raises():
    with pytest.raises(ValueError):
        step_vec(*expired_book())  # held position with T0 <= 0


def test_liquidation_adj_negative():  # selling longs at sigma - h and buying shorts at sigma + h only costs
    acc, mk = planted_accountant()
    assert acc.liquidation_adj(mk, 2.0) < 0 and acc.liquidation_adj(mk, 0.0) == approx(0.0)


def test_liquidation_adj_h_above_sigma():  # sigma - h <= 0: a long OTM call liquidates at a vanishing vol, i.e. 0
    E = to_ms("2025-04-25 08:00")
    book = Book([opt_name("BTC", ts("2025-04-25 08:00"), 120_000, "C")], [E], [120_000.0], ["C"])
    book.add_option(0, 1.0, 0.0, T_START)
    F = 100_000.0 * math.exp(BASIS * (E - T1) / YEAR_MS)
    mk = book.make_mark(T1, 100_000.0, [F], [0.5])
    adj = Accountant(book, mk).liquidation_adj(mk, 60.0)  # 0.5 - 0.6 < 0
    assert adj == approx(-value(book, mk), rel=1e-9)


def test_missing_delivery_settles_at_spot():  # no delivery price: coin payoff at D = S, counted
    acc, _ = planted_accountant()
    book = acc.book
    mk = mark(book, E_CALL)
    coin0 = book.coin_balance
    acc.settle(E_CALL, math.nan, mk)
    payoff = (mk.S - 98_000.0) / mk.S
    e = pd.Timestamp(E_CALL, unit="ms", tz="UTC")
    assert acc.no_delivery == 1 and book.qty[0] == 0
    assert book.coin_balance - coin0 == approx(2.0 * payoff - costs.delivery_fee_coin(2.0, payoff, e, e), abs=1e-15)
    acc.advance(mark(book, E_CALL + HOUR_MS))  # settled first: the next step no longer raises


def test_fill_needs_the_reference_fair():  # a fair that is not the mark's reference value is refused
    acc, mk = planted_accountant()
    f = Fill(T1, 1, 3, +1, 1.0, 0.01, "maker", 0.0, ("1",))
    with pytest.raises(ValueError):
        acc.fill(f, mk, fair_coin(mk, 3) * 1.01)



# ---------------------------------------------------------------- hand-computed settlement and edge signs

def test_settlement_payoff_hand_computed():
    """A Friday expiry (delivery fee charged) settled at D = 100,000 from a mark at S = F = 101,000:
    long 2 calls K 98,000 pay 0.02 coin each, short 3 puts K 105,000 pay 0.05 each, a long OTM call pays 0.
    Fees min(0.00015 q, 0.125 payoff q): 0.0003 + 0.00045. settlement = S sum q (payoff(D) - intrinsic(F)/F)."""
    e_ms = to_ms("2025-03-28 08:00")
    names = [opt_name("BTC", ts("2025-03-28 08:00"), k, c) for k, c in ((98_000, "C"), (105_000, "P"), (110_000, "C"))]
    book = Book(names, [e_ms] * 3, [98_000.0, 105_000.0, 110_000.0], ["C", "P", "C"])
    for i, q in ((0, 2.0), (1, -3.0), (2, 1.0)):
        book.add_option(i, q, 0.0, e_ms - 48 * HOUR_MS)
    acc = Accountant(book, book.make_mark(e_ms - HOUR_MS, 101_000.0, [101_000.0] * 3, [0.5] * 3))
    mk = book.make_mark(e_ms, 101_000.0, [101_000.0] * 3, [0.5] * 3)
    acc.advance(mk)
    coin0 = book.coin_balance
    s = acc.settle(e_ms, 100_000.0, mk)
    assert book.coin_balance - coin0 == approx(2 * 0.02 - 3 * 0.05 - 0.0003 - 0.00045, abs=1e-15)
    assert s == approx(2 * (2_020.0 - 3_000.0) - 3 * (5_050.0 - 4_000.0), abs=1e-6)  # -5,110 USD
    r = acc.close_day(mk, 0.0)
    assert r["settlement"] == approx(-5_110.0, abs=1e-6) and r["fee_delivery"] == approx(0.00075 * 101_000.0)
    assert (book.qty == 0).all() and acc.no_delivery == 0


@pytest.mark.parametrize("side", [-1, +1])
def test_edge_ref_sign_planted_fill(side):
    """Selling 10 bp of coin above the reference fair, or buying 10 bp below, earns edge_ref = +0.001 qty S; with the
    mark unchanged the P&L is edge - fee."""
    e_ms = to_ms("2025-03-28 08:00")
    book = Book([opt_name("BTC", ts("2025-03-28 08:00"), 100_000, "C")], [e_ms], [100_000.0], ["C"])
    t = to_ms("2025-03-10 12:00")
    mk = book.make_mark(t, 100_000.0, [100_500.0], [0.55])
    acc = Accountant(book, mk)
    fair = fair_coin(mk, 0)
    price, qty, fee = fair - side * 0.001, 1.5, 0.0003 * 1.5
    v0 = value(book, mk)
    edge = acc.fill(Fill(t, 1, 0, side, qty, price, "maker", fee, ("1",)), mk, fair)
    assert edge > 0 and edge == approx(0.001 * qty * 100_000.0)
    assert value(book, mk) - v0 == approx(edge - fee * 100_000.0)
    r = acc.close_day(mk, 0.0)
    assert r["pnl"] == approx(r["edge_ref"] - r["fee_option"]) and r["edge_ref"] == approx(edge)
