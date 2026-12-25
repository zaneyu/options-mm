"""Rest an order at a real quote for an hour, see whether real trades would have filled it, and hold to settlement."""
import numpy as np
import pandas as pd

HOUR = 3600
TICK = 0.01


def quotes(q, margin, improve=False, sides=("sell",), until=None):
    """One order per side, contract and hour. Improving means one cent inside the best quote when there is room.

    `until` is the local standard hour of the climate day at which quoting stops.
    """
    if until is not None:
        q = q[q.hour < until]
    q = q[(q.ask < 1) & (q.bid > 0) & (q.ask > q.bid)]
    room = improve & (q.ask - q.bid > 1.5 * TICK)
    out = []
    if "sell" in sides:
        p = np.where(room, q.ask - TICK, q.ask).round(2)
        out.append(q.assign(sell=True, quote=p)[p - q.fair >= margin])
    if "buy" in sides:
        p = np.where(room, q.bid + TICK, q.bid).round(2)
        out.append(q.assign(sell=False, quote=p)[q.fair - p >= margin])
    return pd.concat(out)


def prepare(trades):
    t = trades[~trades.block]
    t = t.assign(ts=(t.time - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds(), sell=t.taker_yes)
    return t[["ticker", "ts", "price", "count", "sell"]].sort_values("ts")


def fills(o, t, size=50.0, cap=250.0, touch=False):
    """Orders joined to the trades of the next hour.

    Strict: filled only by volume that printed at a worse price than ours, so everyone ahead of us at our own price had
    already traded. Touch: volume at our price counts too, as if we were first in the queue.
    """
    o = o.assign(at=o.ts, ts=o.ts.astype(float)).sort_values("ts")
    x = pd.merge_asof(t, o, on="ts", by=["ticker", "sell"], allow_exact_matches=False, tolerance=float(HOUR))
    x = x.dropna(subset=["at"])
    beyond = np.where(x.sell, x.price - x.quote, x.quote - x.price)
    x = x[beyond > (-1e-9 if touch else 1e-9)]
    keep = [c for c in o.columns if c not in ("ticker", "at", "ts", "sell")]
    f = x.groupby(["ticker", "at", "sell"], sort=False).agg(
        printed=("count", "sum"), **{c: (c, "first") for c in keep}).reset_index().sort_values("at")
    f["size"] = np.minimum(f.printed, size)
    held = f.groupby(["ticker", "sell"])["size"].cumsum()
    f["size"] = (f["size"] - (held - cap).clip(lower=0)).clip(lower=0)
    f = f[f["size"] > 0]
    f["edge"] = np.where(f.sell, f.quote - f.yes, f.yes - f.quote)  # dollars a contract, held to settlement, no fee
    f["pnl"] = f.edge * f["size"]
    f["stake"] = np.where(f.sell, 1 - f.quote, f.quote) * f["size"]
    return f


def interval(f, start=None, end=None, draws=10_000, seed=20261224):
    """Dollars a day and cents a contract, with 95% intervals from whole weeks drawn with replacement."""
    days = pd.date_range(start or f.day.min(), end or f.day.max())
    d = f.groupby("day")[["pnl", "size"]].sum().reindex(days, fill_value=0.0)
    w = d.assign(n=1).groupby(np.arange(len(d)) // 7).sum().to_numpy()
    s = w[np.random.default_rng(seed).integers(0, len(w), (draws, len(w)))].sum(1)
    q = [0.025, 0.975]
    return {"days": len(d), "fills": len(f), "contracts": round(float(d["size"].sum())),
            "usd": round(float(d.pnl.sum())), "usd_day": round(float(d.pnl.mean()), 2),
            "usd_day_ci": np.quantile(s[:, 0] / s[:, 2], q).round(2).tolist(),
            "cents": round(100 * float(d.pnl.sum() / d["size"].sum()), 3),
            "p": round(float((1 + (s[:, 0] <= 0).sum()) / (1 + draws)), 5),  # one-sided, for a mean above zero
            "cents_ci": (100 * np.quantile(s[:, 0] / np.maximum(s[:, 1], 1e-9), q)).round(3).tolist()}


def crossings(q, margin, size=50.0, rate=0.07, until=None):
    """The same idea with no fill assumption: hit the quoted bid, pay the taker fee, once per contract at most."""
    if until is not None:
        q = q[q.hour < until]
    fee = rate * q.bid * (1 - q.bid)
    f = q[(q.bid > 0) & (q.ask < 1) & (q.bid - fee - q.fair >= margin)].sort_values("ts").drop_duplicates("ticker")
    f = f.assign(sell=True, quote=f.bid, size=size, edge=f.bid - f.yes - rate * f.bid * (1 - f.bid))
    return f.assign(pnl=f.edge * size, stake=(1 - f.bid) * size)
