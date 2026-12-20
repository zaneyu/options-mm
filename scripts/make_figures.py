"""Four figures of the holdout run, from its results only (``results/holdout/BTC/``), never the store.

- ``cum_pnl_attribution.png``: the chosen run's cumulative daily P&L over the identity terms (positive terms stacked up,
  negative down, costs as one negative band) with the total as a line;
- ``markout_curve.png``: per-fill mean markouts at 1 m, 5 m, 60 m, H1 and H2 by tenor bucket. 1/5/60 m (delta) are
  means over all fills; H1/H2 (theta + vol) are means over the 5% leave-out sample only (the fills where both are
  finite; refused if the two counts differ), never sums;
- ``edge_vs_adverse.png``: per-fill reference edge against the 60 m delta markout, by moneyness;
- ``inventory_vega.png``: the chosen run's end-of-day net vega per tenor bucket through time against +-V_ref.

Inputs: ``summary.json`` (the chosen key), ``frozen_daily.parquet``, ``by_bucket.csv``, and ``sizing.csv`` from
``{results}/design/BTC/`` for the V_ref limit lines. Deterministic output (Agg backend, fixed metadata).
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

TERMS = ("delta", "gamma", "theta", "vega", "vanna", "volga", "carry", "residual", "hedge")
COSTS = ("fee_option", "fee_hedge", "slip_hedge", "fee_delivery")
BUCKETS = ("(0,7]", "(7,30]", "(30,120]")
META = {"Software": "make_figures"}
DPI = 110


def _save(fig, path: Path) -> Path:
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, metadata=META)
    plt.close(fig)
    return path


def _chosen_daily(holdout: Path) -> pd.DataFrame:
    key = json.loads((holdout / "summary.json").read_text())["frozen"]["chosen"]
    d = pd.read_parquet(holdout / "frozen_daily.parquet")
    d = d[d["key"] == key].copy()
    d["day"] = pd.to_datetime(d["day"], utc=True)
    return d.sort_values("day").reset_index(drop=True)


def cum_pnl(holdout: Path, out: Path) -> Path:
    d = _chosen_daily(holdout)
    comps = {"edge_ref": d["edge_ref"], **{t: d[t] for t in TERMS}, "settlement": d["settlement"],
             "basis": d["basis"], "fees and slippage": -d[list(COSTS)].sum(axis=1)}
    cum = pd.DataFrame({k: v.fillna(0.0).cumsum() for k, v in comps.items()})
    pos, neg = cum.clip(lower=0.0), cum.clip(upper=0.0)
    x = d["day"].dt.tz_localize(None)
    cmap = plt.get_cmap("tab20")
    cols = [cmap(i) for i in range(len(cum.columns))]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.stackplot(x, *(pos[c] for c in cum.columns), colors=cols, labels=list(cum.columns), alpha=0.85)
    ax.stackplot(x, *(neg[c] for c in cum.columns), colors=cols, alpha=0.85)
    ax.plot(x, d["pnl"].fillna(0.0).cumsum(), color="black", lw=1.8, label="cumulative P&L")
    ax.axhline(0, color="grey", lw=0.6)
    ax.set_ylabel("cumulative USD")
    ax.set_title("Holdout: cumulative P&L and its attribution (chosen run)")
    ax.legend(ncol=3, fontsize=7, loc="upper left")
    return _save(fig, out / "cum_pnl_attribution.png")


def _buckets(holdout: Path, by: str) -> pd.DataFrame:
    b = pd.read_csv(holdout / "by_bucket.csv")
    return b[b["by"] == by].reset_index(drop=True)


def markout_curve(holdout: Path, out: Path) -> Path:
    t = _buckets(holdout, "tenor")
    xs = ["1 m", "5 m", "60 m", "H1", "H2"]
    fig, ax = plt.subplots(figsize=(8, 5))
    for lvl in BUCKETS:
        r = t[t["level"] == lvl]
        if r.empty:
            continue
        r = r.iloc[0]
        for j in (1, 2):  # H_j adds two means: they must be over one population (run_holdout.by_bucket_means)
            if r[f"mo_th{j}_n"] != r[f"mo_vol{j}_n"]:
                raise ValueError(f"{lvl}: theta and vol at H{j} are not over the same fills "
                                 f"({r[f'mo_th{j}_n']} vs {r[f'mo_vol{j}_n']})")
        ys = [r["mo_d1_mean"], r["mo_d5_mean"], r["mo_d60_mean"], r["mo_th1_mean"] + r["mo_vol1_mean"],
              r["mo_th2_mean"] + r["mo_vol2_mean"]]
        ax.plot(xs, ys, marker="o", label=f"{lvl} d (n={int(r['n'])})")
    ax.axhline(0, color="grey", lw=0.6)
    ax.set_ylabel("mean markout per fill, USD")
    ax.set_xlabel("horizon (1/5/60 m: delta, all fills; H1/H2: theta + vol, 5% leave-out sample only)")
    ax.set_title("Markouts by tenor bucket (per-fill means)")
    ax.legend(fontsize=8)
    return _save(fig, out / "markout_curve.png")


def edge_vs_adverse(holdout: Path, out: Path) -> Path:
    m = _buckets(holdout, "moneyness")
    m = m[m["level"] != "out"]
    x = np.arange(len(m))
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - 0.2, m["edge_ref_per_fill"], 0.4, label="reference edge per fill")
    ax.bar(x + 0.2, m["mo_d60_mean"], 0.4, label="60 m delta markout per fill")
    ax.set_xticks(x, m["level"])
    ax.axhline(0, color="grey", lw=0.6)
    ax.set_xlabel("moneyness k = ln(K/F)")
    ax.set_ylabel("USD per fill")
    ax.set_title("Edge against adverse selection, by moneyness")
    ax.legend()
    return _save(fig, out / "edge_vs_adverse.png")


def inventory_vega(holdout: Path, out: Path) -> Path:
    d = _chosen_daily(holdout)
    x = d["day"].dt.tz_localize(None)
    sz = holdout.parent.parent / "design" / "BTC" / "sizing.csv"
    if not sz.is_file():
        raise FileNotFoundError(f"{sz}: the V_ref limit lines need the design sizing")
    v = dict(pd.read_csv(sz).itertuples(index=False, name=None))
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    for b, ax in enumerate(axes):
        ax.plot(x, d[f"vega_b{b}"], lw=1.2, label=f"net vega, bucket {b} d {BUCKETS[b]}")
        ref = float(v[f"V_ref_b{b}"])
        ax.axhline(ref, color="red", ls="--", lw=0.9, label="+-V_ref")
        ax.axhline(-ref, color="red", ls="--", lw=0.9)
        ax.axhline(0, color="grey", lw=0.5)
        ax.set_ylabel("USD per vol point")
        ax.legend(fontsize=8, loc="upper left")
    axes[0].set_title("End-of-day net vega by tenor bucket against its limit V_ref")
    return _save(fig, out / "inventory_vega.png")


def main(holdout, out=None) -> list[Path]:
    holdout = Path(holdout)
    out = holdout / "figures" if out is None else Path(out)
    out.mkdir(parents=True, exist_ok=True)
    return [cum_pnl(holdout, out), markout_curve(holdout, out), edge_vs_adverse(holdout, out),
            inventory_vega(holdout, out)]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--holdout", type=Path, default=Path(__file__).resolve().parents[1] / "results/holdout/BTC")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    for f in main(a.holdout, a.out):
        print(f)
    sys.exit(0)
