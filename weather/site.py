"""Data for the web page, from the committed run: python -m weather.site explore|test OUT.json"""
import json
import sys

import numpy as np
import pandas as pd

from weather import maker, model, panel, run

NAMES = {"NY": "New York", "CHI": "Chicago", "MIA": "Miami", "AUS": "Austin", "DEN": "Denver", "PHIL": "Philadelphia",
         "LAX": "Los Angeles", "TBOS": "Boston", "TDC": "Washington", "TATL": "Atlanta", "TDAL": "Dallas",
         "TPHX": "Phoenix", "TSFO": "San Francisco", "TSEA": "Seattle", "TLV": "Las Vegas", "TMIN": "Minneapolis",
         "TNOLA": "New Orleans", "TOKC": "Oklahoma City", "TSATX": "San Antonio", "THOU": "Houston"}
CARDS, AT, FEE = 60, -4, 0.07


def label(r):
    if r.strike_type == "less":
        return f"{r.cap_strike - 1:.0f}° or less"
    if r.strike_type == "greater":
        return f"{r.floor_strike + 1:.0f}° or more"
    return f"{r.floor_strike:.0f}° to {r.cap_strike:.0f}°"


def cards(q, seed=20261224):
    """City-days drawn at random, as they stood at eight in the evening before. Prices in cents."""
    s = q[q.hour == AT]
    s = s[(s.groupby("event").bid.transform("min") > 0) & (s.groupby("event").ask.transform("max") < 1)]
    days = s[["series", "day"]].drop_duplicates().sample(frac=1, random_state=seed)
    climate = panel._read("climate").drop_duplicates(["station", "day"]).set_index(["station", "day"]).high
    out = []
    for r in days.itertuples():
        g = s[(s.series == r.series) & (s.day == r.day)]
        g = g.assign(low=g.floor_strike.fillna(-999)).sort_values("low")
        key = (g.station.iloc[0], r.day)
        if key not in climate.index:
            continue
        out.append({"city": NAMES[r.series.removeprefix("KXHIGH")], "date": str(r.day.date()),
                    "forecast": round(float(g["mean"].iloc[0])), "high": int(climate[key]),
                    "won": int(g.yes.to_numpy().argmax()),
                    "strip": [[label(x), round(100 * x.bid), round(100 * x.ask), round(100 * x.fcst),
                               round(100 * x.fair, 1)] for x in g.itertuples()]})
        if len(out) == CARDS:
            return out
    return out


def main(part, path):
    res = json.loads((run.OUT / f"{part}.json").read_text())
    q, t, m = panel.load(*(run.EXPLORE if part == "explore" else run.TEST))
    if part == "explore":
        q = run.walk(q)
        q["event"] = q.groupby(["series", "day", "ts"], sort=False).ngroup()
    else:
        q["fair"] = model.price(q, {int(k): v for k, v in json.loads(run.FROZEN.read_text())["fit"].items()})
    start, end = res["period"]
    t, r = maker.prepare(t), run.RULE
    plain = q.assign(fair=q.mid / q.groupby("event").mid.transform("sum"))

    def curve(on=q, side="sell", size=r["size"]):
        f = maker.fills(maker.quotes(on, r["margin"], r["improve"], (side,), r["until"]), t, size, 5 * size)
        d = f.groupby("day").pnl.sum().reindex(pd.date_range(start, end), fill_value=0.0).cumsum()
        return [0, *(int(round(v)) for v in d.iloc[6::7]), int(round(d.iloc[-1]))]

    curves = {"rule": curve(), "plain": curve(plain), "buy": curve(side="buy")}
    assert abs(curves["rule"][-1] - res["primary"]["usd"]) <= 1
    early = q[(q.hour < r["until"])].assign(n=lambda x: 1 / x.groupby(["series", "day"]).ts.transform("nunique"))
    share = []
    for lo, hi in ((0, .05), (.05, .1), (.1, .2), (.2, .3), (.3, .4), (.4, .6), (.6, 1)):
        g = early[(early.mid > lo) & (early.mid <= hi)]
        share.append([round(100 * lo), round(100 * hi), round(100 * float(np.average(g.ask, weights=g.n)), 1),
                      round(100 * float(np.average(g.yes, weights=g.n)), 1), round(float(g.n.sum()))])
    keep = ("period", "city_days", "primary", "crossing", "resting_all", "resting_sold", "resting_bought", "log_loss",
            "holm", "first_cities", "new_cities", "buy_side", "market_only", "all_day", "without_best_5",
            "first_in_queue", "max_stake_day", "mean_stake_day", "worst_days", "sizes", "margins", "by_quarter",
            "by_hour")
    out = {"part": part, "cities": int(q.series.nunique()), **{k: res[k] for k in keep}, "curves": curves,
           "bySize": {str(int(s)): curve(size=s) for s in (10.0, 50.0, 200.0, 1000.0)}, "asked": share, "cards": cards(q)}
    with open(path, "w") as f:
        f.write(json.dumps(out, separators=(",", ":")) + "\n")
    print({k: v[-1] for k, v in curves.items()}, {k: v[-1] for k, v in out["bySize"].items()}, share, len(out["cards"]))
    print(out["cards"][0])


if __name__ == "__main__":
    main(*sys.argv[1:])
