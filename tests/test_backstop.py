"""Second study (docs/backstop.md): marks from prints, the fill rule and the accounts."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("numba")
from backstop import marks, sim  # noqa: E402

DAY = 86_400_000
T0 = 1_735_689_600_000  # 2025-01-01


def tape(n=4000, days=6, seed=1, vol=0.6, over=0.0):
    """Prints of six strikes and two expiries on one price path, marked at a flat vol and a 1% forward premium."""
    rng = np.random.default_rng(seed)
    t = np.sort(rng.integers(T0, T0 + days * DAY, n))
    S = 90_000 * np.exp(np.cumsum(rng.normal(0, 4e-4, n)))
    k = rng.choice([80_000.0, 85_000, 90_000, 95_000, 100_000, 110_000], n)
    texp = np.where(rng.random(n) < 0.5, T0 + 3 * DAY + 8 * 3_600_000, T0 + 30 * DAY + 8 * 3_600_000)
    call, side = rng.random(n) < 0.5, rng.choice([-1, 1], n)
    keep = texp > t + DAY // 12
    t, S, k, texp, call, side = (a[keep] for a in (t, S, k, texp, call, side))
    fwd, T = 1.01, (texp - t) / marks.YEAR_MS
    v, d = marks.values(S, k / fwd, T, np.full(len(t), vol), call)
    return pd.DataFrame({"t": t, "texp": texp, "k": k, "call": call, "side": side, "S": S, "fwd": fwd, "T": T,
                         "vol": vol, "price": v / S + side * over, "mark": v / S, "amount": 1.0, "fair": v / S, "delta": d})


FUNDING = pd.DataFrame({"t": [T0, T0 + 40 * DAY], "rate": [0.0, 0.0]})


def test_forward_and_vol_are_recovered_from_a_print():
    o = tape(300)
    p, S, k = (o[c].to_numpy() for c in ("price", "S", "k"))
    r = marks.forward_ratio(p, S, k, o["T"].to_numpy(), o["vol"].to_numpy(), o["call"].to_numpy())
    assert np.nanmax(np.abs(r - 1.01)) < 1e-6 and np.isfinite(r).mean() > 0.2
    v = marks.implied(p * S, S, k / 1.01, o["T"].to_numpy(), o["call"].to_numpy())
    assert np.nanmax(np.abs(v - 0.6)) < 1e-3


def test_grid_marks_match_the_model_and_ignore_later_prints():
    o = tape()
    grid, S, inst, V, D = marks.value_grid(o.copy(), T0 + 6 * DAY)
    g = 100
    ok = (inst["texp"] > grid[g]).to_numpy() & np.isfinite(V[:, g])
    T = (inst["texp"].to_numpy() - grid[g]) / marks.YEAR_MS
    want, _ = marks.values(np.full(len(inst), S[g]), inst["k"].to_numpy() / 1.01, T, np.full(len(inst), 0.6),
                           inst["call"].to_numpy())
    assert ok.sum() > 15 and np.abs(V[ok, g] - want[ok]).max() < 5
    later = o.copy()
    late = later["t"] > grid[g]
    later.loc[late, "vol"] = 1.5
    V2 = marks.value_grid(later, T0 + 6 * DAY)[3]
    np.testing.assert_array_equal(V[:, :g + 1], V2[:, :g + 1])


def test_only_a_strictly_worse_print_fills():
    o = tape(400, over=0.0065)
    o["row"] = 0
    r = sim.Rules(width_bp=60)
    assert len(sim.candidates(o, r)) > 0
    k = sim.candidates(o, r)
    q = sim.tick((o["fair"] + o["side"] * 0.006).to_numpy(), o["side"].to_numpy() > 0)
    assert ((k["side"] * (k["price"] - k["quote"])) > 0).all()
    o["price"] = q  # the print is exactly at our quote
    assert len(sim.candidates(o, r)) == 0


def test_limits_and_accounts():
    o = tape(over=0.02)
    end = T0 + 6 * DAY
    book = marks.value_grid(o, end)
    free = sim.Rules(option_fee=0, perp_cost=0, delivery_fee=0, clip=0.5, limit=2, band=0)
    daily, risk, fills = sim.simulate(o, book, free, FUNDING)
    assert fills["size"].max() <= 0.5 and risk["gross"].max() <= 2 * len(book[2])
    np.testing.assert_allclose(daily["net"], daily[sim.PARTS].sum(axis=1))
    edge = (fills["size"] * fills["side"] * (fills["quote"] - fills["mark"]) * fills["S"]).sum()
    assert daily["edge"].sum() == pytest.approx(edge)
    paid = sim.simulate(o, book, sim.Rules(clip=0.5, limit=2, band=0), FUNDING)[0]
    assert paid["net"].sum() < daily["net"].sum()
    assert (paid[["option_fees", "hedge_costs"]].sum() < 0).all()
    capped = sim.simulate(o, book, sim.Rules(clip=0.5, limit=2, band=0, total=3), FUNDING)[1]
    assert risk["gross"].max() > 3 >= capped["gross"].max() - 1e-9


def test_no_free_money_when_takers_pay_exactly_the_mark():
    o = tape()
    book = marks.value_grid(o, T0 + 6 * DAY)
    assert len(sim.simulate(o, book, sim.Rules(), FUNDING)[2]) == 0
    # selling at 60 bp over a correct mark keeps about 60 bp of the index a day later
    o = tape(over=0.0065)
    book = marks.value_grid(o, T0 + 6 * DAY)
    r = sim.Rules(option_fee=0, perp_cost=0)
    k = sim.simulate(o, book, r, FUNDING)[2]
    x = sim.day_after(k, book, r)
    assert x.sum() / k.loc[x.notna(), "size"].sum() == pytest.approx(0.0062 * 90_000, rel=0.25)
