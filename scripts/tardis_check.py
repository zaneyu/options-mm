"""Value the saved design and holdout fills against historical top-of-book quotes (docs/tardis-check.md, committed
before any quote was read). Data source: Tardis.dev, the free first-of-month Deribit ``quotes`` files.

Stages: ``fetch`` downloads one day at a time to ``$TARDIS_DATA`` (default ``~/tardis-deribit``, never the repository),
keeps the quotes of the instruments filled that day and deletes the download; ``score`` writes aggregates to
``results/tardis_check/BTC/summary.json``. The licence bars publishing the quotes, so nothing per quote or per fill is
written under the repository. Nothing is simulated: the fills are the ones the design and holdout runs saved.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

KEY = "BTC_mark_h4_k1_b2_L1_q0.5_ct_c0"
DAYS = [str(d.date()) for d in pd.date_range("2024-12-01", "2026-11-01", freq="MS")]
HOLDOUT_START = "2025-12-01"
URL = "https://datasets.tardis.dev/v1/deribit/quotes/{:%Y/%m/%d}/OPTIONS.csv.gz"
REPS, SEED = 10_000, 20261222
DAY_MS = 86_400_000
MARKOUTS = {"60s": 60_000, "300s": 300_000}
EPS = 1e-9  # coin; the simulator's prices are k * tick, the files' are parsed decimals
REPO = Path(__file__).resolve().parents[1]


def store() -> Path:
    p = Path(os.environ.get("TARDIS_DATA") or Path.home() / "tardis-deribit").expanduser().resolve()
    if p == REPO or REPO in p.parents:
        raise RuntimeError(f"{p} is inside the repository; the quotes must stay out of it")
    return p


def split(day: str) -> str:
    return "holdout" if day >= HOLDOUT_START else "design"


def day_fills(results: Path, day: str) -> pd.DataFrame:
    f = pd.read_parquet(results / split(day) / "BTC" / "runs" / KEY / "fills.parquet")
    t0 = int(pd.Timestamp(day, tz="UTC").value // 1_000_000)
    return f[(f["t_ms"] >= t0) & (f["t_ms"] < t0 + DAY_MS)].reset_index(drop=True)


def read_quotes(path, symbols) -> pd.DataFrame:
    """``ts`` (exchange time, us), ``inst``, ``bid``, ``ask`` of ``symbols`` (NaN for an empty side), in time order."""
    import pyarrow as pa
    import pyarrow.compute as pc
    from pyarrow import csv

    cols = ["symbol", "timestamp", "ask_price", "bid_price"]
    types = {"symbol": pa.string(), "timestamp": pa.int64(), "ask_price": pa.float64(), "bid_price": pa.float64()}
    want, parts = pa.array(sorted(symbols), pa.string()), []
    with pa.input_stream(str(path), compression="gzip") as raw:
        for b in csv.open_csv(raw, read_options=csv.ReadOptions(block_size=1 << 25),
                              convert_options=csv.ConvertOptions(include_columns=cols, column_types=types)):
            parts.append(b.filter(pc.is_in(b["symbol"], value_set=want)))
    q = pa.Table.from_batches(parts).to_pandas().rename(
        columns={"symbol": "inst", "timestamp": "ts", "ask_price": "ask", "bid_price": "bid"})
    for c in ("bid", "ask"):
        q[c] = q[c].where(q[c] > 0)
    return q.sort_values("ts", kind="stable", ignore_index=True)[["ts", "inst", "bid", "ask"]]


def value_fills(fills: pd.DataFrame, quotes: pd.DataFrame) -> pd.DataFrame:
    """``fills`` (original order) with the last top of book strictly before the print (``bid``, ``ask``, ``age_s``),
    ``edge_book`` = our_side * (mid - price) * S * qty in USD, the same against the mid 60 s and 300 s later
    (``mark_*``; NaN past the day's end), and ``place``: where a maker fill's price stood in that
    book."""
    f = fills.reset_index(drop=True).assign(inst=lambda d: d["inst"].astype(str), _row=lambda d: np.arange(len(d)))
    q = quotes.assign(inst=quotes["inst"].astype(str), q_ts=quotes["ts"])
    end = (f["t_ms"] // DAY_MS + 1) * DAY_MS

    def asof(shift_ms):
        g = f.assign(_t=(f["t_ms"] + shift_ms) * 1000).sort_values("_t", kind="stable")
        m = pd.merge_asof(g, q, left_on="_t", right_on="ts", by="inst", allow_exact_matches=False)
        return m.sort_values("_row", kind="stable").reset_index(drop=True)

    side, usd = f["our_side"].to_numpy(float), (f["S"] * f["qty"]).to_numpy(float)
    m = asof(0)
    out = f.assign(bid=m["bid"], ask=m["ask"], age_s=m["_t"].sub(m["q_ts"]) / 1e6)
    out["edge_book"] = side * ((out["bid"] + out["ask"]) / 2 - out["price"]) * usd
    for name, h in MARKOUTS.items():
        a = asof(h)
        v = side * ((a["bid"] + a["ask"]) / 2 - f["price"]) * usd
        out[f"mark_{name}"] = v.where(f["t_ms"] + h < end)
    near, far = np.where(side > 0, out["bid"], -out["ask"]), np.where(side > 0, out["ask"], -out["bid"])
    p = side * out["price"].to_numpy(float)
    place = np.select([p >= far - EPS, p > near + EPS, p >= near - EPS], ["through_far_touch", "inside", "at_touch"],
                      "behind")
    # a crossed fill is a take at the print's price, not a resting quote: it has no place in the book
    out["place"] = np.where(np.isfinite(out["edge_book"]) & (out["kind"] == "maker"), place, None)
    return out.drop(columns="_row")


def summarise(v: pd.DataFrame, reps: int = REPS, seed: int = SEED) -> dict:
    """Means per fill over the fills with a two-sided book, with percentile intervals from resampling whole days."""
    d = v[np.isfinite(v["edge_book"]) & np.isfinite(v["edge_ref"])]
    out = {"n_fills": int(len(v)), "n": int(len(d)), "n_days": int(d["day"].nunique())}
    if d.empty:
        return out
    i = np.random.default_rng(seed).integers(0, out["n_days"], size=(reps, out["n_days"]))

    def mean_ci(x):
        ok = np.isfinite(x)
        g = pd.DataFrame({"day": d["day"], "x": x.where(ok, 0.0), "n": ok.astype(float)}).groupby("day").sum()
        s, n = g["x"].to_numpy(), g["n"].to_numpy()
        if not n.sum():
            return {"mean": None, "ci": None, "n": 0}
        with np.errstate(invalid="ignore", divide="ignore"):
            b = s[i].sum(axis=1) / n[i].sum(axis=1)
        return {"mean": float(s.sum() / n.sum()), "ci": [float(z) for z in np.nanquantile(b, [0.025, 0.975])],
                "n": int(n.sum())}

    out |= {"edge_book": mean_ci(d["edge_book"]), "edge_ref": mean_ci(d["edge_ref"]),
            "gap": mean_ci(d["edge_ref"] - d["edge_book"]),
            "edge_book_net_fee": mean_ci(d["edge_book"] - d["fee"] * d["S"]),
            **{f"mark_{k}": mean_ci(d[f"mark_{k}"]) for k in MARKOUTS},
            "place_maker": {"n": int(d["place"].notna().sum())} | {
                k: int((d["place"] == k).sum()) for k in ("behind", "at_touch", "inside", "through_far_touch")},
            "median_quote_age_s": float(d["age_s"].median())}
    return out


def verdict(ci) -> str:
    return "positive" if ci[0] > 0 else "negative" if ci[1] < 0 else "unresolved"


def fetch(results: Path, days) -> None:
    root = store()
    root.mkdir(parents=True, exist_ok=True)
    for day in days:
        dst = root / f"BTC_{day}.parquet"
        if dst.is_file():
            continue
        raw = root / f"{day}.csv.gz"
        subprocess.run(["curl", "-fsSL", "--retry", "3", "-o", str(raw), URL.format(pd.Timestamp(day))], check=True)
        q = read_quotes(raw, set(day_fills(results, day)["inst"].astype(str)))
        q.to_parquet(dst.with_suffix(".tmp"))
        dst.with_suffix(".tmp").rename(dst)
        raw.unlink()
        print(f"{day}: kept {len(q)} quotes", flush=True)


def score(results: Path) -> dict:
    v = pd.concat([value_fills(day_fills(results, d), pd.read_parquet(store() / f"BTC_{d}.parquet")).assign(day=d)
                   for d in DAYS], ignore_index=True)
    s = {"plan": "docs/tardis-check.md", "source": "Tardis.dev, free first-of-month Deribit quotes", "key": KEY,
         "days": DAYS, "holdout_days": [d for d in DAYS if split(d) == "holdout"], "reps": REPS, "seed": SEED,
         "all": summarise(v)}
    s |= {k: summarise(v[v["day"].map(split) == k]) for k in ("design", "holdout")}
    s |= {f"kind_{k}": summarise(v[v["kind"] == k]) for k in ("maker", "crossed")}
    return {"verdict": verdict(s["all"]["edge_book"]["ci"])} | s


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("stage", choices=("fetch", "score"))
    p.add_argument("--results", type=Path, default=REPO / "results", help="where the saved runs are")
    p.add_argument("--out", type=Path, default=REPO / "results" / "tardis_check" / "BTC")
    p.add_argument("--days", nargs="+", choices=DAYS, default=DAYS)
    a = p.parse_args(argv)
    if a.stage == "fetch":
        fetch(a.results, a.days)
        return 0
    s = score(a.results)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "summary.json").write_text(json.dumps(s, indent=1) + "\n")
    print(s["verdict"], json.dumps(s["all"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
