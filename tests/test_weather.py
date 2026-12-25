import numpy as np
import pandas as pd
import pytest

from weather import fair, maker, model, panel


def strip(day="2025-03-02", ts=0, mids=(.1, .3, .4, .2)):
    n = len(mids)
    return pd.DataFrame({
        "series": "X", "day": pd.Timestamp(day), "ts": ts, "ticker": [f"{day}-{i}" for i in range(n)],
        "strike_type": ["less"] + ["between"] * (n - 2) + ["greater"],
        "floor_strike": [np.nan, 50.0, 52.0, 53.0], "cap_strike": [50.0, 51.0, 53.0, np.nan],
        "mean": 51.0, "sd": 2.0, "bias": 0.0, "scale": 1.0, "mid": mids, "yes": [0.0, 1.0, 0.0, 0.0]})


def test_brackets_cover_every_temperature_once():
    p = fair.probability(strip())
    assert p.sum() == pytest.approx(1.0)
    assert p[1] == pytest.approx(p[1:3].max())  # 50 to 51 holds the centre
    assert p[0] == pytest.approx(fair.cdf(49, strip().iloc[0]))


def test_calibration_never_sees_the_same_or_previous_day():
    days = pd.date_range("2023-01-01", periods=500)
    fc = pd.DataFrame({"station": "K", "day": days, "mean": 50.0, "sd": 2.0})
    rng = np.random.default_rng(0)
    cl = pd.DataFrame({"station": "K", "day": days, "high": 51 + rng.normal(0, 2, 500)})
    a = fair.calibrate(fc, cl)
    late = cl.assign(high=cl.high.where(cl.day < days[449], 500.0))
    b = fair.calibrate(fc, late)
    same = a.day <= days[450]
    pd.testing.assert_frame_equal(a.loc[same, ["bias", "scale"]], b.loc[same, ["bias", "scale"]])
    assert b.bias.iloc[-1] > 100


def test_bulletin_is_the_right_run_for_the_right_day():
    b = pd.DataFrame({"station": "K", "txn": [70.0, 71.0, 55.0], "xnd": [2.0, 2.0, 2.0],
                      "runtime": pd.to_datetime(["2025-03-01 19:00", "2025-03-02 01:00", "2025-03-01 19:00"], utc=True),
                      "ftime": pd.to_datetime(["2025-03-03 00:00", "2025-03-03 00:00", "2025-03-02 12:00"], utc=True)})
    f = fair.bulletins(b, "evening")
    assert f[["day", "mean"]].values.tolist() == [[pd.Timestamp("2025-03-02"), 70.0]]
    hour = pd.Timedelta(hours=1)
    moved = b.assign(runtime=b.runtime - hour, txn=b.txn + 1)
    assert fair.bulletins(moved, "evening")["mean"].tolist() == [71.0]  # the label used from May 2026
    assert fair.bulletins(pd.concat([moved, b]), "evening")["mean"].tolist() == [70.0]
    assert len(fair.bulletins(b.assign(runtime=b.runtime + hour), "evening")) == 0  # never a later one


def test_model_prices_add_up_and_the_fit_finds_the_weights():
    rng, rows = np.random.default_rng(1), []
    for e in range(3000):
        m, f = rng.dirichlet([2] * 5), rng.dirichlet([2] * 5)
        p = m**1.1 * f**0.4
        y = rng.multinomial(1, p / p.sum())
        rows.append(pd.DataFrame({"series": "X", "day": e, "event": e, "slot": 0, "mid": m, "fcst": f, "yes": y}))
    q = pd.concat(rows, ignore_index=True)
    par = model.fit(q)
    assert par[0] == pytest.approx((1.1, 0.4), abs=0.08)
    assert np.allclose(q.assign(p=model.price(q, par)).groupby("event").p.sum(), 1)


def order(**k):
    return pd.DataFrame([{"ticker": "A", "ts": 0, "bid": .20, "ask": .24, "fair": .18, "yes": 0.0, "day": 0, "hour": 3, **k}])


def trade(ts, price, count, taker_yes=True):
    return maker.prepare(pd.DataFrame([{"ticker": "A", "time": pd.Timestamp(ts, unit="s", tz="UTC"), "price": price,
                                        "count": count, "taker_yes": taker_yes, "block": False}]))


def test_strict_fill_needs_a_worse_price_and_the_next_hour():
    o = maker.quotes(order(), 0.02, improve=False)
    assert o.quote.tolist() == [.24]
    assert len(maker.fills(o, trade(60, .24, 30))) == 0
    assert len(maker.fills(o, trade(60, .24, 30), touch=True)) == 1
    assert len(maker.fills(o, trade(60, .25, 30, taker_yes=False))) == 0
    assert len(maker.fills(o, trade(0, .25, 30))) == 0
    assert len(maker.fills(o, trade(3700, .25, 30))) == 0
    f = maker.fills(o, trade(60, .25, 30))
    assert f["size"].tolist() == [30] and f.pnl.iloc[0] == pytest.approx(30 * .24)


def test_loss_when_the_bracket_wins_and_caps():
    o = maker.quotes(order(yes=1.0), 0.02, improve=False)
    f = maker.fills(o, trade(60, .30, 900), size=50)
    assert f["size"].tolist() == [50] and f.pnl.iloc[0] == pytest.approx(-50 * .76)
    many = pd.concat([order(ts=3600 * i) for i in range(4)])
    t = pd.concat([trade(3600 * i + 5, .30, 100) for i in range(4)]).sort_values("ts")
    assert maker.fills(maker.quotes(many, 0.0, False), t, size=50, cap=120)["size"].tolist() == [50, 50, 20]


def test_margin_and_improving():
    assert len(maker.quotes(order(fair=.23), 0.02, improve=False)) == 0
    assert maker.quotes(order(), 0.02, improve=True).quote.tolist() == [.23]
    assert maker.quotes(order(ask=.21), 0.02, improve=True).quote.tolist() == [.21]
    assert maker.quotes(order(fair=.30), 0.02, True, ("buy",)).quote.tolist() == [.21]


def test_quoting_stops_at_the_hour():
    assert len(maker.quotes(order(hour=9), 0.02, until=10)) == 1
    assert len(maker.quotes(order(hour=10), 0.02, until=10)) == 0
    assert len(maker.crossings(order(fair=.1, hour=10), 0.02, until=10)) == 0


def test_interval_counts_days_without_a_fill():
    f = pd.DataFrame({"day": pd.to_datetime(["2025-01-01", "2025-01-10"]), "pnl": [10.0, 10.0], "size": [5.0, 5.0]})
    r = maker.interval(f, "2025-01-01", "2025-01-20")
    assert (r["days"], r["usd_day"], r["cents"]) == (20, 1.0, 200.0)


def test_crossing_pays_the_bid_and_the_fee():
    f = maker.crossings(order(fair=.10), 0.02, size=10)
    assert f.pnl.iloc[0] == pytest.approx(10 * (.20 - .07 * .2 * .8))
    assert len(maker.crossings(order(fair=.18), 0.02)) == 0


def test_blank_labels_are_rebuilt_from_the_ticker(tmp_path, monkeypatch):
    kinds = ["less", "between", "between", "between", "between", "greater"]
    codes = ["T49", "B49.5", "B51.5", "B53.5", "B55.5", "T56"]
    lo, hi = [np.nan, 49, 51, 53, 55, 56], [49, 50, 52, 54, 56, np.nan]
    full = pd.concat([pd.DataFrame({
        "ticker": [f"KXHIGHNY-X{w}-{c}" for c in codes], "series": "KXHIGHNY", "day": pd.Timestamp("2025-01-20")
        + pd.Timedelta(days=w), "strike_type": kinds, "floor_strike": lo, "cap_strike": hi,
        "result": ["yes" if i == w else "no" for i in range(6)], "rules_primary": "", "status": "",
        "expiration_value": ""}) for w in range(6)], ignore_index=True)
    (tmp_path / "markets").mkdir()
    cut = full.copy()
    cut.loc[cut.result == "yes", ["strike_type", "floor_strike", "cap_strike"]] = np.nan
    cut.to_parquet(tmp_path / "markets" / "KXHIGHNY.parquet")
    monkeypatch.setattr(panel, "DATA", tmp_path)
    got = panel.markets("2025-01-01", "2025-12-31")
    cols = ["ticker", "strike_type", "floor_strike", "cap_strike"]
    pd.testing.assert_frame_equal(got[cols], full[cols], check_dtype=False)
