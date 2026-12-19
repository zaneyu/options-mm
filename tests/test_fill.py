import math

import pandas as pd
import pytest
from pytest import approx
from volsurface import costs

from optmm.config import option_maker_fee_coin
from optmm.fill import Depletion, Fill, crossed_slices, maker_qty, match
from optmm.quote import Quote

D = "2025-06-02"
T0 = int(pd.Timestamp(D, tz="UTC").value // 1_000_000)
B = ([0.010, 0.012], [1.0, 2.0])  # taker-buy prints, best first
QB = Quote(0.009, 0.011, 0.5, 0.6, 0.0)


def test_inside_after_better_prices():
    assert maker_qty(+1, *B, 0.011, 5, .5) == 2.0


@pytest.mark.parametrize("q,exp", [(0.0, 0.0), (0.5, 1.0), (1.0, 2.0)])
def test_equal_price_queue_share(q, exp):
    assert maker_qty(+1, *B, 0.012, 5, q) == exp


def test_outside():
    assert maker_qty(+1, *B, 0.013, 5, .5) == 0


def test_sell_mirrored():
    assert maker_qty(-1, [0.012, 0.010], [1.0, 2.0], 0.011, 5, .5) == 2.0


def test_sell_outside_and_equal():
    assert maker_qty(-1, [0.012, 0.010], [1.0, 2.0], 0.009, 5, .5) == 0
    assert maker_qty(-1, [0.012, 0.010], [1.0, 2.0], 0.010, 5, .5) == 1.0


def test_resting_caps():
    assert maker_qty(+1, *B, 0.009, 0.4, .5) == 0.4


def test_withdrawn_side_never_fills():
    assert maker_qty(+1, *B, math.nan, 5, .5) == 0
    assert crossed_slices(+1, *B, math.nan, 5) == []


def test_crossed_slices_best_first_up_to_resting():
    # taker buy prints 0.006, 0.007, 0.010 against our bid 0.009: the two below it are through, best first
    assert crossed_slices(+1, [0.006, 0.007, 0.010], [1.0, 1.0, 1.0], 0.009, 1.5) == [(1.0, 0.006), (0.5, 0.007)]
    # taker sell prints 0.014, 0.012, 0.010 against our ask 0.011: 0.014 then 0.012 are through
    assert crossed_slices(-1, [0.014, 0.012, 0.010], [0.5, 2.0, 1.0], 0.011, 1.0) == [(0.5, 0.014), (0.5, 0.012)]
    # a print at our price is not through
    assert crossed_slices(+1, [0.009], [1.0], 0.009, 1.0) == []


def test_crossed_first_one_side_once():
    f = match(T0, 1, 0, +1, [0.008, 0.012], [1, 1], ("a",), QB, 1, 1, .5, "trade", D)
    assert (f.kind, f.our_side, f.qty, f.price) == ("crossed", +1, 1.0, 0.008)
    assert f.fee_coin == costs.option_fee_coin(1.0, 0.008, D)
    assert (f.t_ms, f.oid, f.inst, f.tids) == (T0, 1, 0, ("a",))


def test_withdraw_mode_fills_ask():  # same order, "withdraw" -> maker sell 1.0 at 0.011, maker fee
    f = match(T0, 1, 0, +1, [0.008, 0.012], [1, 1], ("a",), QB, 1, 1, .5, "withdraw", D)
    assert (f.kind, f.our_side, f.qty, f.price) == ("maker", -1, 1.0, 0.011)
    assert f.fee_coin == approx(option_maker_fee_coin(1.0, 0.011, D))


def test_crossed_vwap_and_fee_per_slice():
    # taker sell through our ask 0.011 at 0.020 then 0.013, up to resting 1.0
    f = match(T0, 7, 3, -1, [0.020, 0.013, 0.010], [0.4, 2.0, 1.0], ("x", "y", "z"), QB, 1, 1, .5, "trade", D)
    assert (f.kind, f.our_side, f.qty) == ("crossed", -1, approx(1.0))
    assert f.price == approx((0.4 * 0.020 + 0.6 * 0.013) / 1.0)
    assert f.fee_coin == approx(costs.option_fee_coin(0.4, 0.020, D) + costs.option_fee_coin(0.6, 0.013, D))
    assert f.tids == ("x", "y", "z")


def test_maker_sell_side_and_no_fill():
    # taker sell at 0.010 then 0.008 reaches our bid 0.009 after 1.0 printed above it
    f = match(T0, 2, 0, -1, [0.010, 0.008], [1.0, 1.0], ("a", "b"), QB, 1, 1, .5, "trade", D)
    assert (f.kind, f.our_side, f.qty, f.price) == ("maker", +1, 1.0, 0.009)
    assert f.fee_coin == approx(option_maker_fee_coin(1.0, 0.009, D))
    assert match(T0, 3, 0, +1, [0.0105], [1.0], ("c",), QB, 1, 1, .5, "trade", D) is None
    assert match(T0, 3, 0, +1, [0.012], [1.0], ("c",), QB, 1, 0, .5, "trade", D) is None  # ask fully depleted


def test_crossed_side_with_nothing_resting_lets_maker_fill():
    # the bid is crossed but has nothing resting: no crossed fill; the ask still makes
    f = match(T0, 4, 0, +1, [0.008, 0.012], [1, 1], ("a",), QB, 0, 1, .5, "trade", D)
    assert (f.kind, f.our_side, f.qty, f.price) == ("maker", -1, 1.0, 0.011)


def test_fill_is_a_dataclass():
    f = Fill(T0, 1, 0, +1, 1.0, 0.01, "maker", 0.0003, ("a",))
    assert f.qty == 1.0 and f.kind == "maker"


def test_depletion_until_fill_plus_L():
    d = Depletion()
    assert d.remaining(0, -1, T0, 1.0) == 1.0
    d.record(0, -1, 0.6, T0, 1000)
    assert d.remaining(0, -1, T0 + 999, 1.0) == approx(0.4) and d.remaining(0, -1, T0 + 1000, 1.0) == 1.0
    assert d.remaining(0, +1, T0 + 1, 1.0) == 1.0 and d.remaining(1, -1, T0 + 1, 1.0) == 1.0


def test_depletion_two_fills_refill_at_last_plus_L():
    d = Depletion()
    d.record(0, -1, 0.6, T0, 1000)
    d.record(0, -1, 0.3, T0 + 500, 1000)
    assert d.remaining(0, -1, T0 + 1000, 1.0) == approx(0.1)
    assert d.remaining(0, -1, T0 + 1499, 1.0) == approx(0.1)
    assert d.remaining(0, -1, T0 + 1500, 1.0) == 1.0


def test_depletion_new_episode_after_refill():
    d = Depletion()
    d.record(0, +1, 0.6, T0, 1000)
    d.record(0, +1, 0.3, T0 + 1000, 1000)  # first episode already refilled: starts afresh
    assert d.remaining(0, +1, T0 + 1500, 1.0) == approx(0.7)
    assert d.remaining(0, +1, T0 + 2000, 1.0) == 1.0


def test_q0_equal_price_is_exactly_zero():
    # sum - better - (1-q)*equal cancels to 2.78e-17 here; the rule gives exactly 0
    assert maker_qty(+1, [0.010, 0.011], [0.1, 0.2], 0.011, 5, 0.0) == 0
    assert match(T0, 5, 0, +1, [0.010, 0.011], [0.1, 0.2], ("a", "b"), QB, 1, 1, 0.0, "trade", D) is None


def test_depletion_residue_snaps_to_zero_and_never_fills():
    d = Depletion()
    for i, x in enumerate((0.6, 0.3, 0.1)):
        d.record(0, -1, x, T0 + i, 1000)
    rest = d.remaining(0, -1, T0 + 10, 1.0)
    assert rest == 0
    assert match(T0 + 10, 6, 0, +1, [0.012], [1.0], ("a",), QB, 1, rest, .5, "trade", D) is None


def test_crossed_branch_not_taken_on_dust():
    dust = 1.0 - 0.6 - 0.3 - 0.1  # 1.11e-16
    assert 0 < dust < 1e-9
    assert crossed_slices(+1, [0.008, 0.012], [1, 1], 0.009, dust) == []
    f = match(T0, 8, 0, +1, [0.008, 0.012], [1, 1], ("a",), QB, dust, 1, .5, "trade", D)
    assert (f.kind, f.our_side, f.qty, f.price) == ("maker", -1, 1.0, 0.011)
