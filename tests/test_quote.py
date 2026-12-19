import numpy as np
import pytest
from pytest import approx

from optmm import config, quote
from optmm.quote import QuoteCfg, make_quote, round_ask, round_bid, side_allowed, unit_greeks

S = config.tick_steps("BTC")
V_REF, G_REF, POS = 1000.0, 500.0, 10.0
X = (100_000.0, 135_000.0, 30 / 365, "C")  # price ~0.0033 coin: tick 0.0001
X_DEEP = (100_000.0, 110_000.0, 10 / 365, "C")  # ~0.00002 coin at sigma 0.2


def cfg(h=2.0, kappa=1.0):
    return QuoteCfg(h, kappa, 1.0, (V_REF,) * 3, G_REF, POS)


def test_bucket_is_config_bucket():
    assert quote.bucket is config.bucket and quote.T_lt_2d is config.T_lt_2d


def test_symmetric_without_skew():
    q = make_quote(*X, sigma=0.6, V_b=0, cfg=cfg(h=2, kappa=1), steps=S)
    assert (q.bid_iv, q.ask_iv) == approx((0.58, 0.62))


def test_long_vega_shades_down():
    assert make_quote(*X, 0.6, V_REF / 2, cfg(h=2, kappa=1), S).skew == approx(0.5)
    q = make_quote(*X, 0.6, V_REF / 2, cfg(h=2, kappa=1), S)
    assert (q.bid_iv, q.ask_iv) == approx((0.575, 0.615))


def test_skew_capped():
    q = make_quote(*X, 0.6, V_REF, cfg(h=2, kappa=3), S)
    assert (q.bid_iv, q.ask_iv) == approx((0.56, 0.60))
    q = make_quote(*X, 0.6, -V_REF, cfg(h=2, kappa=3), S)
    assert (q.bid_iv, q.ask_iv) == approx((0.60, 0.64))


@pytest.mark.parametrize("p,b,a", [(0.00123, 0.0012, 0.0013), (0.00537, 0.005, 0.0055), (0.0049, 0.0049, 0.0049),
                                   (0.0123, 0.012, 0.0125)])
def test_ticks(p, b, a):
    assert (round_bid(p, S), round_ask(p, S)) == approx((b, a))


def test_one_tick_apart():  # both round to the same price -> ask == bid + 0.0001
    q = make_quote(*X, sigma=0.6, V_b=0, cfg=cfg(h=0.0, kappa=0), steps=S)
    assert q.ask == approx(q.bid + 0.0001)


def test_gap_uses_coarse_tick_at_boundary(monkeypatch):  # bid exactly 0.005 needs ask 0.0055 (0.0051 is off-grid)
    monkeypatch.setattr(quote.black76, "price_coin", lambda *a: 0.005)
    q = make_quote(*X, 0.6, 0, cfg(h=0.0, kappa=0), S)
    assert (q.bid, q.ask) == approx((0.005, 0.0055))


def test_bid_withdrawn_at_zero():  # (RF4) X_DEEP: ~0.00002 coin, so the bid rounds to 0
    q = make_quote(*X_DEEP, sigma=0.2, V_b=0, cfg=cfg(h=1, kappa=0), steps=S)
    assert np.isnan(q.bid) and q.ask == approx(0.0001)


def test_bid_withdrawn_at_nonpositive_iv():
    q = make_quote(*X, sigma=0.01, V_b=0, cfg=cfg(h=2, kappa=0), steps=S)
    assert np.isnan(q.bid) and np.isnan(q.bid_iv) and q.ask >= 0.0001


def test_out_of_bucket_is_all_nan():
    q = make_quote(100_000.0, 135_000.0, 200 / 365, "C", 0.6, 0, cfg(), S)
    assert np.isnan([q.bid, q.ask]).all()


def at_limit(limit):
    """(size, vega1, gamma1, V_b, G, pos, cfg, b) with the book already at +limit on one measure, others flat."""
    v, g, p = {"vega": (V_REF, 0.0, 0.0), "gamma": (0.0, G_REF, 0.0), "position": (0.0, 0.0, POS)}[limit]
    return 1.0, 10.0, 5.0, v, g, p, cfg(), 1


@pytest.mark.parametrize("limit", ["vega", "gamma", "position"])
def test_limit_withdraws_breaching_side_only(limit):  # buying breaches, selling reduces
    args = at_limit(limit)
    assert not side_allowed(+1, *args) and side_allowed(-1, *args)


def test_limit_short_side_mirrors():
    args = (1.0, 10.0, 5.0, -V_REF, -G_REF, -POS, cfg(), 1)
    assert not side_allowed(-1, *args) and side_allowed(+1, *args)


def test_limit_inside_allows_both():
    args = (1.0, 10.0, 5.0, 0.0, 0.0, 0.0, cfg(), 2)
    assert side_allowed(+1, *args) and side_allowed(-1, *args)


def test_unit_greeks_scaling():
    F, K, T, kind = X
    vega, gam = unit_greeks(F, K, T, 0.6, kind, 99_000.0)
    from volsurface import black76
    g = black76.greeks_usd(F, K, T, 0.6, kind)
    assert vega == approx(g["vega"] * 0.01) and gam == approx(g["gamma"] * F * 99_000.0 * 0.01)
