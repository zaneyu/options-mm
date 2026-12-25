"""Why it stopped: python -m weather.after. Written after the test result was seen, so it explains and does not test.

One row a quarter, for the seven cities listed all along and for the thirteen new ones.
"""
import json

import numpy as np
import pandas as pd

from weather import maker, model, panel, run


def quarters(q, t, m):
    out, t, r = panel.resting(t, m), maker.prepare(t), run.RULE
    f = maker.fills(maker.quotes(q, r["margin"], r["improve"], until=r["until"]), t, r["size"], r["cap"])
    x = maker.crossings(q, r["margin"], r["size"], until=r["until"])
    q = q[q.hour < r["until"]].assign(market=q.mid / q.groupby("event").mid.transform("sum"))
    rows = []
    for (quarter, first), g in q.groupby([q.day.dt.to_period("Q"), q.series.isin(run.FIRST)]):
        def pick(d):
            return d[(d.day.dt.to_period("Q") == quarter) & (d.series.isin(run.FIRST) == first)]
        a, b = quarter.start_time, min(quarter.end_time.normalize(), pd.Timestamp(run.TEST[1]))
        w = g[g.yes == 1].groupby(["series", "day"])[["market", "fair"]].agg(lambda p: -np.log(p.clip(1e-9)).mean())
        strips = g.groupby("event")[["ask", "bid"]].sum().median()
        weight = model.fit(g.assign(slot=0))[0]
        rows.append({"quarter": str(quarter), "first_cities": bool(first), "city_days": len(w),
                     "offers_sum": round(float(strips.ask), 3), "bids_sum": round(float(strips.bid), 3),
                     "market_log_loss": round(float(w.market.mean()), 4),
                     "gain": round(float((w.market - w.fair).mean()), 4) if g.fair.notna().all() else None,
                     "weight_market": round(weight[0], 3), "weight_forecast": round(weight[1], 3),
                     **{k: maker.interval(pick(d), a, b) if len(pick(d)) else None
                        for k, d in (("rule", f), ("crossing", x), ("resting", out))}})
    return rows


def main():
    q, t, m = panel.load(*run.EXPLORE)
    w = run.walk(q)
    lead = q[q.day < w.day.min()].assign(fair=np.nan)
    rows = quarters(pd.concat([lead, w]).assign(event=lambda d: d.groupby(["series", "day", "ts"]).ngroup()), t, m)
    q, t, m = panel.load(*run.TEST)
    q["fair"] = model.price(q, {int(k): v for k, v in json.loads(run.FROZEN.read_text())["fit"].items()})
    rows += quarters(q, t, m)
    x = maker.crossings(q, run.RULE["margin"], run.RULE["size"], until=run.RULE["until"])
    late = {"crossing_from_6_may": maker.interval(x[x.day >= run.FIXED], run.FIXED, run.TEST[1])}
    (run.OUT / "after.json").write_text(json.dumps({"quarters": rows, **late}, indent=1) + "\n")
    print(late)
    for r in rows:
        print(r["quarter"], r["first_cities"], r["offers_sum"], r["weight_forecast"], r["gain"],
              *((r[k] or {}).get("cents") for k in ("rule", "crossing", "resting")), (r["rule"] or {}).get("usd_day"),
              (r["rule"] or {}).get("usd_day_ci"))


if __name__ == "__main__":
    main()
