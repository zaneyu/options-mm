"""The third study.

    python -m weather.run explore   # 2024-25: walk-forward by quarter, then the fit that the test uses
    python -m weather.run test      # 2026: once, with the rule and the fit as committed
"""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from weather import maker, model, panel
from weather.cities import CITIES

ROOT = Path(__file__).resolve().parents[1]
OUT, FROZEN = ROOT / "results" / "weather", ROOT / "weather" / "frozen.json"
RULE = {"margin": 0.02, "improve": False, "size": 50.0, "cap": 250.0, "until": 10}
EXPLORE, TEST = ("2024-01-01", "2025-12-31"), ("2026-01-01", "2026-12-23")
FIXED = "2026-05-06"  # the first run had no forecasts from this day on (docs/weather.md)
FIRST = [s for s, c in CITIES.items() if c.first]


def walk(q):
    """Price each quarter with a fit on everything before it."""
    q, out = q.assign(quarter=q.day.dt.to_period("Q")), []
    for p in sorted(q.quarter.unique())[1:]:
        now = q[q.quarter == p].copy()
        now["event"] = pd.factorize(now.event)[0]
        out.append(now.assign(fair=model.price(now, model.fit(q[q.day < p.start_time - pd.Timedelta(days=2)]))))
    return pd.concat(out)


def log_loss(q):
    w = q[q.yes == 1].copy()
    w["market"] = w.mid / q.groupby("event").mid.sum().reindex(w.event).to_numpy()
    r = w.groupby(["series", "day"])[["market", "fcst", "fair"]].agg(lambda p: -np.log(p.clip(lower=1e-9)).mean())
    d = r.market - r.fair
    k = d.groupby(d.index.get_level_values("day")).mean()
    k = k.groupby((k.index - k.index.min()).days // 7).mean()
    i = np.random.default_rng(20261224).integers(0, len(k), (10_000, len(k)))
    draws = k.to_numpy()[i].mean(1)
    return {**r.mean().round(4).to_dict(), "p": round(float((1 + (draws <= 0).sum()) / 10_001), 5), "gain_over_market": round(float(k.mean()), 4),
            "gain_ci": np.quantile(draws, [0.025, 0.975]).round(4).tolist()}


def tables(q, trades, m, start, end):
    t, r = maker.prepare(trades), RULE
    ends = dict(start=start, end=end)

    def go(margin=r["margin"], improve=r["improve"], sides=("sell",), touch=False, size=r["size"], cap=r["cap"], on=q,
           until=r["until"]):
        return maker.fills(maker.quotes(on, margin, improve, sides, until), t, size, cap, touch)

    def show(f):
        return maker.interval(f, **ends) if len(f) else None

    f = go()
    worst = f.groupby("day").pnl.sum().sort_values()
    real = panel.resting(trades, m)
    out = {
        "period": [start, end], "rule": r, "city_days": int(q.groupby(["series", "day"]).ngroups),
        "primary": show(f),
        "max_stake_day": round(float(f.groupby("day").stake.sum().max())),
        "mean_stake_day": round(float(f.groupby("day").stake.sum().mean())),
        "worst_days": worst.head(5).round(0).tolist(), "best_days": worst.tail(5).round(0).tolist(),
        "without_best_5": show(f[~f.day.isin(worst.index[-5:])]),
        "crossing": show(maker.crossings(q, r["margin"], r["size"], until=r["until"])),
        "resting_all": show(real), "resting_sold": show(real[real.sell]), "resting_bought": show(real[~real.sell]),
        "log_loss": log_loss(q),
        "first_cities": show(f[f.series.isin(FIRST)]), "new_cities": show(f[~f.series.isin(FIRST)]),
        **({"from_6_may": maker.interval(f[f.day >= FIXED], FIXED, end)} if end > FIXED else {}),
        "buy_side": show(go(sides=("buy",))), "first_in_queue": show(go(touch=True)), "improve": show(go(improve=True)),
        "market_only": show(go(on=q.assign(fair=q.mid / q.groupby("event").mid.transform("sum")))),
        "all_day": show(go(until=None)),
        "margins": {str(x): show(go(margin=x)) for x in (0.0, 0.01, 0.02, 0.03, 0.05, 0.08)},
        "sizes": {str(x): show(go(size=x, cap=5 * x)) for x in (10.0, 50.0, 200.0, 1000.0)},
        "by_price": {str(k): show(g) for k, g in f.groupby(pd.cut(f.quote, [0, .1, .2, .35, .5, .65, 1]), observed=True)},
        "by_hour": {str(k): show(g) for k, g in (lambda a: a.groupby(pd.cut(a.hour, model.CUTS), observed=True))(go(until=None))},
        "by_quarter": {str(k): maker.interval(g, max(k.start_time, pd.Timestamp(start)),
                                              min(k.end_time.normalize(), pd.Timestamp(end)))
                       for k, g in f.groupby(f.day.dt.to_period("Q"))},
        "by_city": {k: show(g) for k, g in f.groupby("series")},
    }
    p = sorted((out[k]["p"], k) for k in ("log_loss", "crossing", "resting_all"))
    out["holm"], floor = {}, 0.0
    for i, (v, k) in enumerate(p):
        floor = max(floor, min(1.0, (3 - i) * v))
        out["holm"][k] = round(floor, 5)
    daily = f.groupby("day").pnl.sum().reindex(pd.date_range(start, end), fill_value=0.0)
    return out, daily


def save(name, out, daily):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(out, indent=1) + "\n")
    daily.round(2).rename("usd").rename_axis("day").to_csv(OUT / f"{name}_daily.csv")
    print(json.dumps({k: out[k] for k in list(out)[:16]}, indent=1))


def explore():
    q, t, m = panel.load(*EXPLORE)
    FROZEN.write_text(json.dumps({"rule": RULE, "fit": model.fit(q)}, indent=1) + "\n")
    w = walk(q)
    w["event"] = w.groupby(["series", "day", "ts"], sort=False).ngroup()
    m = m[m.day >= w.day.min()]
    save("explore", *tables(w, t[t.ticker.isin(m.ticker)], m, str(w.day.min().date()), EXPLORE[1]))


def test():
    if (OUT / "test.json").exists():
        raise SystemExit("the test has been run; it is not run again")
    if subprocess.run(["git", "status", "--porcelain", "weather", "docs/weather.md"], cwd=ROOT, capture_output=True,
                      text=True, check=True).stdout.strip():
        raise SystemExit("commit the plan, the rule and the fit first")
    frozen = json.loads(FROZEN.read_text())
    if frozen["rule"] != RULE:
        raise SystemExit("the rule is not the frozen one")
    q, t, m = panel.load(*TEST)
    q["fair"] = model.price(q, {int(k): v for k, v in frozen["fit"].items()})
    save("test", *tables(q, t, m, *TEST))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["explore", "test"])
    {"explore": explore, "test": test}[ap.parse_args().what]()
