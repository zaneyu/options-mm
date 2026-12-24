"""After the fact, not part of the plan: how much of the second study's test result is two crash hours, and what is left
if the whole book is capped. Writes results/backstop/BTC/episodes.json.
"""

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backstop import marks, sim  # noqa: E402

CRASHES = {"10 October 2025": ("2025-10-10 21:00", "2025-10-10 23:00"), "4 December 2026": ("2026-12-04 22:00", "2026-12-05 00:00")}
SPANS = {"explore": ("2024-12-01", "2025-05-31"), "test": ("2025-06-01", "2026-12-23")}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--store", required=True)
    a.add_argument("--funding", required=True)
    a = a.parse_args()
    funding = pd.read_parquet(a.funding)
    base = sim.Rules()
    out = {}
    for part, (start, end) in SPANS.items():
        o = marks.load_prints(a.store, start, end)
        o["row"] = 0
        who = pd.MultiIndex.from_frame(o[["texp", "k"]])
        keep = who.isin(who[o.index.isin(sim.candidates(o, base).index)].unique())
        book = marks.value_grid(o, int(pd.Timestamp(end, tz="UTC").value // 10**6) + sim.DAY, keep)
        dates = pd.date_range(start, end)
        r = out[part] = {"start": start, "caps": {}}
        for cap in (np.inf, 200.0, 50.0):
            held, risk, f = sim.simulate(o, book, replace(base, total=cap), funding)
            x = sim.day_after(f, book, base)
            t = pd.to_datetime(f["t"], unit="ms")
            day = x.groupby(t.dt.floor("D")).sum().reindex(dates, fill_value=0.0)
            m, ci = sim.weekly_interval(day)
            row = {"day_after": m, "ci": ci, "held": float(held["net"].mean()), "fills": len(f),
                   "max_btc_held": float(risk["gross"].max())}
            crash = np.zeros(len(f), bool)
            if part == "test":
                row["crashes"] = {}
                for name, (s, e) in CRASHES.items():
                    c = ((t >= s) & (t < e)).to_numpy()
                    crash |= c
                    row["crashes"][name] = {"fills": int(c.sum()), "btc": float(f["size"][c].sum()), "usd": float(x[c].sum())}
                rest = x[~crash].groupby(t[~crash].dt.floor("D")).sum().reindex(dates, fill_value=0.0)
                row["without_crashes"] = dict(zip(("mean", "ci"), sim.weekly_interval(rest)))
            r["caps"]["none" if cap == np.inf else str(int(cap))] = row
            if cap == np.inf:
                r["running_total"] = [round(float(v)) for v in day.cumsum()]
    path = ROOT / "results" / "backstop" / "BTC" / "episodes.json"
    path.write_text(json.dumps(out) + "\n")
    for part in out:
        print(json.dumps(out[part]["caps"], indent=1))


if __name__ == "__main__":
    main()
