"""Data for the web page, from the committed run: python -m weather.site OUT.json"""
import json
import sys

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


def running(q, t):
    """Daily dollars of the rule, of the same rule without the forecast, and of buying."""
    t, r = maker.prepare(t), run.RULE
    plain = q.assign(fair=q.mid / q.groupby("event").mid.transform("sum"))

    def daily(on, side="sell"):
        f = maker.fills(maker.quotes(on, r["margin"], r["improve"], (side,), r["until"]), t, r["size"], r["cap"])
        return f.groupby("day").pnl.sum()
    return {"rule": daily(q), "plain": daily(plain), "buy": daily(q, "buy")}


def main(path):
    explore, test, after = (json.loads((run.OUT / f"{k}.json").read_text()) for k in ("explore", "test", "after"))
    q, t, _ = panel.load(*run.EXPLORE)
    w = run.walk(q)
    w["event"] = w.groupby(["series", "day", "ts"], sort=False).ngroup()
    early = running(w, t)
    q, t, _ = panel.load(*run.TEST)
    q["fair"] = model.price(q, {int(k): v for k, v in json.loads(run.FROZEN.read_text())["fit"].items()})
    late = running(q, t)
    days = pd.date_range(explore["period"][0], test["period"][1])
    curves = {}
    for k in early:
        d = pd.concat([early[k], late[k]]).reindex(days, fill_value=0.0).cumsum()
        curves[k] = [0, *(int(round(v)) for v in d.iloc[6::7]), int(round(d.iloc[-1]))]
    assert abs(curves["rule"][-1] - explore["primary"]["usd"] - test["primary"]["usd"]) <= 2
    keep = ("city_days", "primary", "crossing", "resting_all", "log_loss", "holm", "first_cities", "new_cities",
            "from_6_may", "buy_side", "market_only", "first_in_queue", "sizes", "by_quarter", "max_stake_day")
    first = json.loads((run.OUT / "first_run" / "test.json").read_text())
    out = {"start": str(days[0].date()), "end": str(days[-1].date()), "days": len(days),
           "split": round((pd.Timestamp(run.TEST[0]) - days[0]).days / len(days), 4),
           "explore": {k: explore[k] for k in ("city_days", "primary", "crossing", "market_only")},
           "test": {k: test[k] for k in keep}, "firstRun": first["primary"],
           "crossingLate": after["crossing_from_6_may"], "curves": curves,
           "sums": {k: [int(round(early[k].sum())), int(round(late[k].sum()))] for k in early},
           "quarters": [[r["quarter"], r["offers_sum"], r["weight_forecast"], (r["rule"] or {}).get("cents"),
                         r["resting"]["cents"]] for r in after["quarters"] if r["first_cities"]],
           "cards": cards(q)}
    with open(path, "w") as f:
        f.write(json.dumps(out, separators=(",", ":")) + "\n")
    print({k: (max(v), v[-1]) for k, v in curves.items()}, len(out["cards"]), out["split"])


if __name__ == "__main__":
    main(sys.argv[1])
