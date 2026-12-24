"""What one BTC of fills keeps at each quoting distance, a day later: spread, option fee, opening hedge, price drift.

Descriptive companion to scripts/run_backstop.py (docs/backstop.md); run after it. Works through the prints in
three-month pieces, so positions do not carry between pieces. ``ordinary`` is the test months without the two crash
windows of scripts/backstop_episodes.py, a split made after seeing the result. Writes results/backstop/BTC/widths.json.
"""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backstop import marks, sim  # noqa: E402
from backstop_episodes import CRASHES  # noqa: E402

WIDTHS = (1, 2, 3, 5, 8, 12, 16, 20, 30, 40, 60, 80, 100, 150)
PIECES = [("explore", "2024-12-01", "2025-02-28"), ("explore", "2025-03-01", "2025-05-31"),
          ("test", "2025-06-01", "2025-08-31"), ("test", "2025-09-01", "2025-11-30"),
          ("test", "2025-12-01", "2026-02-28"), ("test", "2026-03-01", "2026-05-31"),
          ("test", "2026-06-01", "2026-08-31"), ("test", "2026-09-01", "2026-12-23")]
KEYS = ["fills", "btc", "spread", "fee", "hedge", "kept"]


def piece(args):
    store, funding, part, start, end = args
    o = marks.load_prints(store, start, end)
    book = marks.value_grid(o, int(pd.Timestamp(end, tz="UTC").value // 10**6) + sim.DAY)
    out, calm = [], []
    for w in WIDTHS:
        rules = replace(sim.Rules(), width_bp=float(w))
        _, _, f = sim.simulate(o, book, rules, funding)
        kept = sim.day_after(f, book, rules)
        f = f[kept.notna()]
        n = f["size"]
        each = np.column_stack([np.ones(len(f)), n, n * f["side"] * (f["quote"] - f["mark"]) * f["S"],
                                -n * f["S"] * np.minimum(rules.option_fee, rules.fee_cap * f["quote"]),
                                -n * f["S"] * f["delta"].abs() * rules.perp_cost, kept[f.index]])
        t = pd.to_datetime(f["t"], unit="ms")
        crash = np.zeros(len(f), bool)
        for s, e in CRASHES.values():
            crash |= ((t >= s) & (t < e)).to_numpy()
        out.append(each.sum(0))
        calm.append(each[~crash].sum(0))
    return part, np.array(out), np.array(calm)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--store", required=True)
    a.add_argument("--funding", required=True)
    a = a.parse_args()
    funding = pd.read_parquet(a.funding)
    total = {"explore": 0.0, "test": 0.0, "ordinary": 0.0}
    with ProcessPoolExecutor(2) as pool:
        for part, x, calm in pool.map(piece, [(a.store, funding, *p) for p in PIECES]):
            total[part] = total[part] + x
            if part == "test":
                total["ordinary"] = total["ordinary"] + calm
    out = {part: [{"width": w, "fills": int(r[0]), "btc": round(r[1], 1),
                   **{k: round(v / r[1], 1) for k, v in zip(KEYS[2:], r[2:])},
                   "drift": round((r[5] - r[2] - r[3] - r[4]) / r[1], 1)} for w, r in zip(WIDTHS, x)]
           for part, x in total.items()}
    path = ROOT / "results" / "backstop" / "BTC" / "widths.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(*(pd.DataFrame(x).to_string() for x in out.values()), sep="\n")


if __name__ == "__main__":
    main()
