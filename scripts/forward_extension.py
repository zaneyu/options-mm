"""Second forward check: the two complete recorded days after the first one (docs/forward-extension.md, committed
before those days were read).

Reads the output of ``run_forward.py --stage download simulate`` for a range that covers ``NEW_DAYS``, and the
recorded books. Writes ``{out}/forward_extension/BTC/summary.json``. It changes nothing in ``{out}/forward``.

New measure, ``edge_vs_book``: the edge of a simulated fill against the recorded mid instead of the model's
reference, in USD, ``our_side * (mid - price) * S * qty``. The mid is interpolated in time between the snapshots
just before and just after the fill, each at most one recorder period away and two-sided.
"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from optmm import books, lock, market, runner

NEW_DAYS = ("2026-12-20", "2026-12-21")
SEEN_DAY = "2026-12-19"  # the first check's day: reported for comparison, never pooled with the new days
REPS, SEED = 10_000, 20261222
DAY_MS, HOUR_MS = 86_400_000, 3_600_000


def _load(name):
    spec = importlib.util.spec_from_file_location(f"_{name}", Path(__file__).resolve().parent / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def edge_vs_book(fills: pd.DataFrame, bk: pd.DataFrame) -> pd.DataFrame:
    """``fills`` with ``mid_before``, ``mid_after``, ``mid`` (interpolated at the fill time) and the USD edges
    ``edge_before``, ``edge_after``, ``edge_book``; NaN where a snapshot is missing, stale or one-sided."""
    two = bk[(bk["bid_price"] > 0) & (bk["ask_price"] > 0)]
    b = pd.DataFrame({"ts": two["ts"].astype(np.int64), "inst": two["instrument_name"].astype(str),
                      "m": (two["bid_price"] + two["ask_price"]) / 2}).sort_values("ts", kind="stable")
    b["_ts"] = b["ts"]
    f = fills.reset_index(drop=True).assign(inst=lambda d: d["inst"].astype(str), _row=lambda d: np.arange(len(d)))
    f = f.sort_values("t_ms", kind="stable")
    for side, how in (("before", "backward"), ("after", "forward")):
        # a fill on a snapshot's own time belongs to the interval that starts there
        f = pd.merge_asof(f, b.rename(columns={"m": f"mid_{side}", "_ts": f"ts_{side}"}), left_on="t_ms", right_on="ts",
                          by="inst", direction=how, tolerance=books.PERIOD_MS,
                          allow_exact_matches=how == "backward").drop(columns="ts")
    w = (f["t_ms"] - f["ts_before"]) / (f["ts_after"] - f["ts_before"])
    f["mid"] = (1 - w) * f["mid_before"] + w * f["mid_after"]
    for col, mid in (("edge_before", "mid_before"), ("edge_after", "mid_after"), ("edge_book", "mid")):
        f[col] = f["our_side"] * (f[mid] - f["price"]) * f["S"] * f["qty"]
    return f.sort_values("_row", kind="stable").drop(columns="_row").reset_index(drop=True)


def edge_summary(e: pd.DataFrame, reps: int = REPS, seed: int = SEED) -> dict:
    """Means over the fills with both snapshots, and percentile intervals from resampling whole UTC hours."""
    d = e.dropna(subset=["edge_book", "edge_ref"])
    out = {"n_fills": int(len(e)), "n": int(len(d)), "n_hours": 0}
    if d.empty:
        return out
    fee = d["fee"] * d["S"]
    g = pd.DataFrame({"h": d["t_ms"] // HOUR_MS, "n": 1.0, "book": d["edge_book"], "ref": d["edge_ref"],
                      "net": d["edge_book"] - fee}).groupby("h").sum()
    x = g.to_numpy(float)
    i = np.random.default_rng(seed).integers(0, len(x), size=(reps, len(x)))
    s = x[i].sum(axis=1)

    def ci(v):
        return [float(q) for q in np.quantile(v, [0.025, 0.975])]

    tot = x.sum(axis=0)
    return out | {
        "n_hours": len(x),
        "edge_book_mean": tot[1] / tot[0], "edge_book_ci": ci(s[:, 1] / s[:, 0]),
        "edge_ref_mean": tot[2] / tot[0], "edge_ref_ci": ci(s[:, 2] / s[:, 0]),
        "offset_mean": (tot[2] - tot[1]) / tot[0], "offset_ci": ci((s[:, 2] - s[:, 1]) / s[:, 0]),
        "edge_book_net_fee_mean": tot[3] / tot[0], "edge_book_net_fee_ci": ci(s[:, 3] / s[:, 0]),
        "edge_before_mean": float(d["edge_before"].mean()), "edge_after_mean": float(d["edge_after"].mean()),
        "edge_book_median": float(d["edge_book"].median()), "share_positive": float((d["edge_book"] > 0).mean())}


def verdict(ci) -> str:
    """The committed reading of the primary interval."""
    return "positive" if ci[0] > 0 else "negative" if ci[1] < 0 else "unresolved"


def day_checks(fills, probes, bk, run) -> dict:
    """The first check's measures, on the rows given (``run``: run_forward's Run, for the fits)."""
    k, n = books.beat_counts(fills, bk)
    ins = books.inside(probes, bk)
    sc = books.side_counts(ins)
    rate = books.fill_rate_inside(ins, fills, books.PERIOD_MS)
    dms: dict = {}

    def dm_at(t):
        day = pd.Timestamp(int(t), unit="ms", tz="UTC").normalize()
        if day not in dms:
            dms[day] = market.load_day("BTC", day, run.cache, runner._is_terminal(day, run.days))
        return dms[day]

    mo = books.mid_offset(bk[bk["ts"] % HOUR_MS == 0], lambda t: market.fit_for(dm_at(t), t, strict=True), dm_at)
    return {"n_snapshots": int(bk["ts"].nunique()), "n_fills": int(len(fills)),
            "beat_share": {"value": k / n if n else None, "n": n}, "inside": sc, "fill_rate_inside": rate,
            "missed_flow_upper": books.missed_flow_upper(sc["pooled"]["share"], rate),
            "mid_offset": mo.to_dict(orient="records"), "edge": edge_summary(edge_vs_book(fills, bk))}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=Path(lock.REPO_ROOT) / "results")
    a = p.parse_args(argv)
    rf = _load("run_forward")
    why = rf._holdout.refusal("BTC", a.out)
    run = rf.Run(a.out, 1)
    why = why or run.sim_problem()
    if why:
        print(f"refused: {why}", file=sys.stderr)
        return 1
    run.use_record()
    if run.last < pd.Timestamp(NEW_DAYS[-1], tz="UTC"):
        print(f"refused: simulate stops at {run.last.date()}", file=sys.stderr)
        return 1
    d = run.d / "runs" / run.chosen_key()
    fills, probes, bk = pd.read_parquet(d / "fills.parquet"), pd.read_parquet(d / "probes.parquet"), run.books()

    def on(df, col, days):
        t0 = [int(pd.Timestamp(x, tz="UTC").value // 1_000_000) for x in days]
        return df[np.logical_or.reduce([(df[col] >= t) & (df[col] < t + DAY_MS) for t in t0])]

    res = {}
    with rf._store(run.data):
        for name, days in ((SEEN_DAY, [SEEN_DAY]), *((x, [x]) for x in NEW_DAYS), ("new_days", NEW_DAYS)):
            res[name] = day_checks(on(fills, "t_ms", days), on(probes, "ts", days), on(bk, "ts", days), run)
    s = {"plan": "docs/forward-extension.md", "key": run.chosen_key(), "code_sha256": rf.config.code_sha256(),
         "sim_days": [str(run.days[0].date()), str(run.days[-1].date())], "book_gaps": bk.attrs["gaps"],
         "reps": REPS, "seed": SEED, "primary": {**{k: res["new_days"]["edge"].get(k) for k in
                                                    ("n", "n_hours", "edge_book_mean", "edge_book_ci")},
                                                 "verdict": verdict(res["new_days"]["edge"]["edge_book_ci"])},
         "days": res}
    out = a.out / "forward_extension" / "BTC"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(s, indent=1, default=float) + "\n")
    print(json.dumps(s["primary"], indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
