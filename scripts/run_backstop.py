"""Run the second study (docs/backstop.md) and write results/backstop/BTC/{explore,test}.json.

    python scripts/run_backstop.py --store $VOLSURFACE_DATA --funding funding.parquet --part explore|test

The store is the one ``volsurface.download`` writes. ``funding.parquet`` holds Deribit's hourly BTC-PERPETUAL funding
(columns t, rate). Prints are never written out; only aggregates are.
"""

import argparse
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backstop import marks, sim  # noqa: E402

PERIODS = {"explore": ("2024-12-01", "2025-05-31"), "test": ("2025-06-01", "2026-12-23")}
SPLITS = {"rest of the first design year": ("2025-06-01", "2025-11-30"),
          "first study's holdout year": ("2025-12-01", "2026-11-30"),
          "December 2026": ("2026-12-01", "2026-12-23")}
WIDTHS = (20, 30, 40, 50, 60, 80, 100)


def verdict(ci):
    return "works on paper" if ci[0] > 0 else "fails" if ci[1] < 0 else "unresolved"


def stats(day, held, fills, after):
    m, ci = sim.weekly_interval(day)
    h, hci = sim.weekly_interval(held["net"])
    size = fills["size"].sum()
    return {"days": len(day), "fills": len(fills), "btc": float(size), "day_after": m, "day_after_ci": ci,
            "held": h, "held_ci": hci, "per_btc": float(after.sum() / size) if size else None,
            "win": float((after.dropna() > 0).mean()) if len(after) else None}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--store", required=True)
    a.add_argument("--funding", required=True)
    a.add_argument("--part", choices=PERIODS, required=True)
    a = a.parse_args()
    start, end = PERIODS[a.part]
    funding = pd.read_parquet(a.funding)
    o = marks.load_prints(a.store, start, end)
    o["row"] = 0
    narrow = replace(sim.Rules(), width_bp=min(WIDTHS))
    hit = np.zeros(len(o), bool)
    hit[sim.candidates(o, narrow).index] = hit[sim.candidates(o, narrow, o["fair_old"]).index] = True
    who = pd.MultiIndex.from_frame(o[["texp", "k"]])
    keep = who.isin(who[hit].unique())
    stop = int(pd.Timestamp(end, tz="UTC").value // 10**6) + sim.DAY
    book = marks.value_grid(o, stop, keep)
    dates = pd.date_range(start, end)

    def run(rules, fair=None):
        held, risk, fills = sim.simulate(o, book, rules, funding, fair)
        after = sim.day_after(fills, book, rules)
        day = after.groupby(pd.to_datetime(fills["t"] // sim.DAY * sim.DAY, unit="ms")).sum().reindex(dates, fill_value=0.0)
        return day, held.reindex(dates), risk, fills, after

    base = sim.Rules()
    day, held, risk, fills, after = run(base)
    order = after.groupby([fills["t"], fills["name"], fills["side"]], observed=True).sum()
    out = {"plan": "docs/backstop.md", "part": a.part, "start": start, "end": end, "rules": {k: v for k, v in asdict(base).items() if k != "total"},
           "prints": len(o), "primary": stats(day, held, fills, after)}
    out["verdict"] = verdict(out["primary"]["day_after_ci"])
    out["money"] = {c: float(held[c].sum()) for c in sim.PARTS + ["net"]}
    out["risk"] = {"max_btc_held": float(risk["gross"].max()), "max_options_held": int(risk["instruments"].max()),
                   "worst_day": float(held["net"].min()),
                   "worst_fall": float((held["net"].cumsum() - held["net"].cumsum().cummax()).min())}
    out["orders"] = {"n": len(order), "days_with_a_fill": int((day != 0).sum()),
                     "top10_share": float(order.nlargest(10).sum() / order.sum())}
    cut = day.drop(day.nlargest(5).index)
    out["without_best_5_days"] = dict(zip(("mean", "ci"), sim.weekly_interval(cut)))
    out["widths"] = {}
    for w in WIDTHS:
        d, h, _, f, x = run(replace(base, width_bp=float(w)))
        out["widths"][w] = stats(d, h, f, x)
    d, h, _, f, x = run(base, o["fair_old"])
    out["previous_print_vol"] = stats(d, h, f, x)
    d, h, _, f, x = run(base, o["fair"].where(o["fair_old"].notna()))
    out["live_vol_on_the_same_prints"] = stats(d, h, f, x)
    d, h, _, f, x = run(replace(base, perp_cost=2 * base.perp_cost))
    out["double_hedge_cost"] = stats(d, h, f, x)
    if a.part == "test":
        out["periods"] = {}
        for name, (s, e) in SPLITS.items():
            m = (pd.to_datetime(fills["t"], unit="ms") >= s) & (pd.to_datetime(fills["t"], unit="ms") < pd.Timestamp(e) + pd.Timedelta(days=1))
            out["periods"][name] = {"start": s, "end": e, **stats(day[s:e], held[s:e], fills[m], after[m])}
    month = lambda x: {str(k): float(v) for k, v in x.groupby(x.index.to_period("M")).sum().items()}  # noqa: E731
    out["months"] = {"day_after": month(day), "held": month(held["net"])}
    path = ROOT / "results" / "backstop" / "BTC" / f"{a.part}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("verdict", "primary", "money", "risk", "orders", "without_best_5_days")}, indent=1))


if __name__ == "__main__":
    main()
