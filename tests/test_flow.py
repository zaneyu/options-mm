import numpy as np
import pandas as pd
import pytest
from volsurface import store

from optmm.flow import build_orders, last_print, listed, load_trades, print_times, trade_id_int
from optmm.lock import BLocked

INST = "BTC-27DEC24-100000-C"
INST2 = "BTC-27DEC24-90000-P"


def ts(s):
    return pd.Timestamp(s, tz="UTC")


def prints(rows):
    """rows: (inst, direction, ts_ms, trade_id, price, amount)."""
    df = pd.DataFrame(rows, columns=["instrument_name", "direction", "timestamp", "trade_id", "price", "amount"])
    df["mark_price"] = df["price"] * 1.01
    df["iv"] = 55.0
    df["block_trade_id"] = None
    df["combo_id"] = None
    return df


def assert_orders_equal(a, b):
    assert a.names == b.names
    for f in ("t_ms", "oid", "inst", "side", "total", "combo", "offsets", "px", "amt", "expiry", "strike", "kind"):
        np.testing.assert_array_equal(getattr(a, f), getattr(b, f))
    assert list(a.tid) == list(b.tid)


def test_trade_id_int():
    assert trade_id_int("351045292") == 351045292 and trade_id_int("ETH-238177307") == 238177307


def test_same_ms_same_side_is_one_order():
    o = build_orders(prints([(INST, "buy", 5, "11", 0.011, 2.0), (INST, "buy", 5, "10", 0.010, 1.0)]))
    assert len(o.t_ms) == 1 and o.total[0] == 3.0 and o.oid[0] == 10 and list(o.px) == [0.010, 0.011]
    assert list(o.tid) == ["10", "11"] and list(o.offsets) == [0, 2]


def test_sell_prints_best_first_is_descending():
    o = build_orders(prints([(INST, "sell", 5, "1", 0.010, 1.0), (INST, "sell", 5, "2", 0.012, 1.0)]))
    assert list(o.side) == [-1] and list(o.px) == [0.012, 0.010]


def test_opposite_sides_same_ms_two_orders():
    o = build_orders(prints([(INST, "buy", 5, "11", 0.011, 1.0), (INST, "sell", 5, "12", 0.010, 2.0)]))
    assert list(o.side) == [1, -1] and list(o.total) == [1.0, 2.0]


def test_sort_by_int_suffix():  # same ms: "ETH-999" before "ETH-1000"
    o = build_orders(prints([(INST, "buy", 5, "ETH-1000", 0.01, 1.0), (INST, "sell", 5, "ETH-999", 0.02, 1.0)]))
    assert list(o.oid) == [999, 1000]


def test_instrument_metadata_and_csr_across_orders():
    o = build_orders(prints([(INST2, "buy", 7, "3", 0.02, 1.0), (INST, "buy", 5, "2", 0.01, 1.0),
                             (INST, "buy", 5, "1", 0.011, 4.0)]))
    assert list(o.t_ms) == [5, 7] and list(o.offsets) == [0, 2, 3]
    assert [o.names[i] for i in o.inst] == [INST, INST2]
    assert list(o.strike[o.inst]) == [100000.0, 90000.0] and list(o.kind[o.inst]) == ["C", "P"]
    assert list(o.tid) == ["2", "1", "3"] and list(o.total) == [5.0, 1.0]


def test_blocks_dropped_combos_split():  # combos absent by default; include_combos -> flagged, never merged
    df = prints([(INST, "buy", 5, str(i), 0.01, 1.0) for i in (1, 2, 3)]).assign(
        block_trade_id=[None, None, "B"], combo_id=[None, "C", None])
    assert len(build_orders(df).t_ms) == 1 and list(build_orders(df, include_combos=True).combo) == [False, True]


def test_never_reads_iv_or_mark():
    df = prints([(INST, "buy", 5, "1", 0.01, 1.0), (INST, "sell", 9, "2", 0.02, 1.0)])
    assert_orders_equal(build_orders(df), build_orders(df.drop(columns=["iv", "mark_price"])))


def test_first_ever_print_not_listed():
    o = build_orders(prints([(INST, "buy", 5_000, "1", 0.01, 1.0)]))
    assert not listed(o, {INST: np.array([5_000])}, {}, 1000)[0]


def test_listed_window_and_prior():
    week = 7 * 86_400_000
    t = 10 * week
    o = build_orders(prints([(INST, "buy", t, "9", 0.01, 1.0)]))
    L = 1000
    assert listed(o, {INST: np.array([t - L, t])}, {}, L)[0]  # closed at t-L
    assert not listed(o, {INST: np.array([t - L + 1, t])}, {}, L)[0]  # inside the latency gap
    assert listed(o, {INST: np.array([t - L - week, t])}, {}, L)[0]  # closed at the lookback edge
    assert not listed(o, {INST: np.array([t - L - week - 1, t])}, {}, L)[0]
    assert listed(o, {INST: np.array([t])}, {INST: t - 3 * 86_400_000}, L)[0]  # prior seed
    assert not listed(o, {INST: np.array([t])}, {INST: t - 8 * 86_400_000}, L)[0]


def test_last_print_and_print_times_sorted():
    df = prints([(INST, "buy", 9, "1", 0.01, 1.0), (INST, "buy", 3, "2", 0.01, 1.0), (INST2, "buy", 4, "3", 0.01, 1.0)])
    assert last_print(df) == {INST: 9, INST2: 4}
    pt = print_times(df)
    assert list(pt[INST]) == [3, 9] and list(pt[INST2]) == [4]


def test_load_locks_before_store(b_locked, monkeypatch):
    monkeypatch.setattr(store, "load_trades", lambda *a, **k: pytest.fail("store read"))
    with pytest.raises(BLocked):
        load_trades("BTC", ts("2025-12-02"), ts("2025-12-03"))


def test_load_drops_blocks_and_iv(b_locked, monkeypatch):
    df = prints([(INST, "buy", 5, "1", 0.01, 1.0), (INST, "buy", 6, "2", 0.01, 1.0)]).assign(block_trade_id=[None, "B"])
    monkeypatch.setattr(store, "load_trades", lambda *a, **k: df)
    out = load_trades("BTC", ts("2025-01-02"), ts("2025-01-03"))
    assert list(out["trade_id"]) == ["1"] and "iv" not in out.columns
