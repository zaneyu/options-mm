"""From a National Blend bulletin to a probability for every contract, using only what was known at the time."""
import numpy as np
import pandas as pd
from scipy.stats import t as student

# On 6 May 2026 the bulletins moved an hour earlier, to 00, 06, 12 and 18 UTC. Either label is accepted and the decision
# still waits for four hours after the old one.
RUNS = {"noon": -11, "evening": -5, "night": 1, "morning": 7}  # bulletin hour, UTC, relative to 00:00 UTC on the climate day
LAG = 4  # hours from the bulletin's nominal hour to the decision; bulletins are out within about an hour and a half
WINDOW, SHRINK, DF = 90, 20.0, 6.0


def bulletins(blend, run):
    """One forecast a station and day: the maximum for the 12 hours ending 00:00 UTC the next day."""
    b = blend.dropna(subset=["txn", "xnd"])
    b = b[b.ftime.dt.hour == 0]
    day = (b.ftime - pd.Timedelta(days=1)).dt.tz_localize(None).dt.normalize()
    early = day + pd.Timedelta(hours=RUNS[run]) - b.runtime.dt.tz_localize(None)
    ok = early.isin([pd.Timedelta(0), pd.Timedelta(hours=1)])
    return pd.DataFrame({"station": b.station[ok], "day": day[ok], "mean": b.txn[ok].astype(float),
                         "sd": b.xnd[ok].astype(float).clip(lower=1.0), "early": early[ok]}).sort_values(
        "early", kind="stable").drop_duplicates(["station", "day"]).drop(columns="early")


def calibrate(fc, climate):
    """Add the station's recent bias and the recent spread of standardised errors.

    Errors enter two days after the climate day, when the report is certainly out.
    """
    d = fc.merge(climate, on=["station", "day"], how="left").sort_values(["station", "day"])
    d["err"] = d.high - d["mean"]
    past = pd.Timedelta(days=2)
    out = []
    for _, g in d.groupby("station"):
        g = g.set_index("day")
        full = g.err.reindex(pd.date_range(g.index.min(), g.index.max()))
        roll = full.shift(freq=past).rolling(f"{WINDOW}D")
        n, m = roll.count().reindex(g.index), roll.mean().reindex(g.index)
        g["bias"], g["n"] = (m * n / (n + SHRINK)), n
        out.append(g.reset_index())
    d = pd.concat(out)
    d["z2"] = ((d.err - d.bias) / d.sd) ** 2
    daily = d.groupby("day").z2.agg(["sum", "count"])
    daily = daily.reindex(pd.date_range(daily.index.min(), daily.index.max()), fill_value=0)
    r = daily.shift(freq=past).rolling("365D").sum()
    d["scale"] = np.sqrt((r["sum"] / r["count"]).reindex(d.day).to_numpy())
    return d[d.n >= 30].dropna(subset=["scale"]).reset_index(drop=True)


def cdf(x, d):
    """P(high <= x) for an integer high: a Student t with the calibrated centre and spread."""
    s = d["sd"] * d["scale"] / np.sqrt(DF / (DF - 2))
    return student.cdf((x + 0.5 - d["mean"] - d["bias"]) / s, DF)


def probability(m):
    """P(yes) for rows with strike_type, floor_strike, cap_strike and the forecast columns."""
    lo = np.where(m.strike_type == "greater", m.floor_strike, m.floor_strike - 1)  # last losing degree below
    hi = np.where(m.strike_type == "less", m.cap_strike - 1, m.cap_strike)  # last winning degree
    below = np.where(m.strike_type == "less", 0.0, cdf(lo, m))
    above = np.where(m.strike_type == "greater", 1.0, cdf(hi, m))
    return np.clip(above - below, 0.0, 1.0)
