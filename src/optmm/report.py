"""Descriptive tables of fills: edge and markouts by moneyness, tenor bucket, taker size decile and hour of day.

None of these is a claim; they are the spec's descriptive outputs.
"""

import numpy as np
import pandas as pd

from optmm import markouts

MONEYNESS_EDGES = (-0.35, -0.15, -0.05, 0.05, 0.15, 0.35)  # in k = ln(K/F); the first interval is closed
TENOR = {0: "(0,7]", 1: "(7,30]", 2: "(30,120]"}
EDGES = ("edge_ref", "edge_own", "edge_mark")
BY = ("moneyness", "tenor", "size_decile", "hour")


def _moneyness(k: np.ndarray) -> np.ndarray:
    e = np.asarray(MONEYNESS_EDGES)
    labels = [f"({a:g},{b:g}]" for a, b in zip(e[:-1], e[1:], strict=True)]
    i = np.searchsorted(e, k, side="left") - 1
    i = np.where(k == e[0], 0, i)
    ok = np.isfinite(k) & (i >= 0) & (i < len(labels))
    return np.where(ok, np.array(labels, dtype=object)[np.clip(i, 0, len(labels) - 1)], "out")


def _decile(x: np.ndarray) -> np.ndarray:
    """1..10 by rank (ties by position), so every decile holds n/10 fills up to rounding."""
    n = len(x)
    r = pd.Series(x).rank(method="first").to_numpy() - 1
    return (np.minimum((r * 10 // max(n, 1)).astype(int), 9) + 1).astype(str)


def _order(by: str):
    e = MONEYNESS_EDGES
    return {"moneyness": [f"({a:g},{b:g}]" for a, b in zip(e[:-1], e[1:], strict=True)] + ["out"],
            "tenor": list(TENOR.values()) + ["out"],
            "size_decile": [str(d) for d in range(1, 11)],
            "hour": [str(h) for h in range(24)]}[by]


def by_bucket(fills: pd.DataFrame) -> pd.DataFrame:
    """Long form: one row per (``by``, ``level``) with ``n`` fills, ``qty``, and the USD sums of ``edge_ref``,
    ``edge_own`` and ``edge_mark`` (``our_side * qty * (fair - price) * S`` at the strategy's own fair and at the
    mark-IV fair) and of every markout column (NaN where absent); ``n_lo`` counts the fills in the leave-out sample,
    which alone carry the theta and vol markouts (NaN without a ``lo_sampled`` column). ``edge_mark`` sums only the
    fills with a finite ``fair_mark``: ``n_mark`` counts them and ``edge_ref_marked`` is edge_ref over those same
    fills, so edge_ref and edge_mark compare like for like. Levels: moneyness from ``k`` (edges ``MONEYNESS_EDGES``),
    tenor from ``bucket``, taker size decile of ``taker_total``, and the UTC hour of ``t_ms``."""
    f = fills
    sq = f["our_side"].to_numpy(float) * f["qty"].to_numpy(float)
    S, px = f["S"].to_numpy(float), f["price"].to_numpy(float)
    vals = {"n": np.ones(len(f)), "qty": f["qty"].to_numpy(float), "edge_ref": f["edge_ref"].to_numpy(float),
            "edge_own": sq * (f["fair_own"].to_numpy(float) - px) * S,
            "edge_mark": sq * (f["fair_mark"].to_numpy(float) - px) * S}
    marked = np.isfinite(f["fair_mark"].to_numpy(float))
    vals["n_mark"] = marked.astype(float)
    vals["edge_ref_marked"] = np.where(marked, vals["edge_ref"], np.nan)
    vals["n_lo"] = f["lo_sampled"].to_numpy(float) if "lo_sampled" in f.columns else np.full(len(f), np.nan)
    for c in markouts.COLS:
        vals[c] = f[c].to_numpy(float) if c in f.columns else np.full(len(f), np.nan)
    v = pd.DataFrame(vals)
    t = f["t_ms"].to_numpy(np.int64)
    levels = {"moneyness": _moneyness(f["k"].to_numpy(float)),
              "tenor": f["bucket"].map(TENOR).fillna("out").to_numpy(object),
              "size_decile": _decile(f["taker_total"].to_numpy(float)),
              "hour": ((t // 3_600_000) % 24).astype(str)}
    out = []
    for by in BY:
        g = v.groupby(levels[by]).sum(min_count=1)
        g = g.reindex([x for x in _order(by) if x in g.index])
        g["n"] = g["n"].fillna(0).astype(int)
        g["n_mark"] = g["n_mark"].fillna(0).astype(int)
        out.append(g.rename_axis("level").reset_index().assign(by=by))
    cols = ["by", "level", "n", "qty", *EDGES, "n_mark", "edge_ref_marked", "n_lo", *markouts.COLS]
    if not out:
        return pd.DataFrame(columns=cols)
    return pd.concat(out, ignore_index=True)[cols]
