"""A fair value for all brackets of one day together.

p_i is proportional to m_i**a * f_i**b, where m is the market mid and f the calibrated forecast, so the brackets always
add up to one. a and b are fitted by maximum likelihood in five stretches of the local day.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from weather.fair import LAG, RUNS, probability

CUTS = [-48, -4, 5, 10, 14, 48]  # local standard hours of the climate day
FLOOR = 0.005


def hourly(candles, markets, forecasts):
    """Every contract and hour of the days whose whole strip of brackets is quoted, with the latest usable forecast."""
    q = candles[["ticker", "ts", "bid", "ask"]].merge(markets, on="ticker")
    q["hour"] = (q.ts - q.day_ts) / 3600
    utc = (q.ts - (q.day - pd.Timestamp("1970-01-01")).dt.total_seconds()) / 3600
    names = list(RUNS)
    q["run"] = np.searchsorted([RUNS[r] + LAG for r in names], utc, side="right") - 1
    q = q[q.run >= 0]
    f = pd.concat([forecasts[r].assign(run=i) for i, r in enumerate(names)])
    q = q.merge(f[["station", "day", "run", "mean", "sd", "bias", "scale"]], on=["station", "day", "run"])
    q["mid"] = ((q.bid + q.ask) / 2).clip(lower=FLOOR)
    q["fcst"] = np.maximum(probability(q), FLOOR)
    g = q.groupby(["series", "day", "ts"])
    total, n = g.mid.transform("sum"), g.mid.transform("size")
    q = q[(n == q.brackets) & total.between(0.8, 1.5)].sort_values(["series", "day", "ts", "ticker"])
    q["event"] = q.groupby(["series", "day", "ts"], sort=False).ngroup()
    q["slot"] = np.digitize(q.hour, CUTS[1:-1])
    return q.reset_index(drop=True)


def _softmax(score, event):
    s = np.exp(score - pd.Series(score).groupby(event).transform("max").to_numpy())
    return s / np.bincount(event, s)[event]


def fit(q):
    """(a, b) for each stretch of the day. Every day counts once, however many hours it was quoted."""
    out = {}
    for slot, g in q.groupby("slot"):
        event = pd.factorize(g.event)[0]
        lm, lf, yes = np.log(g.mid.to_numpy()), np.log(g.fcst.to_numpy()), g.yes.to_numpy()
        w = 1 / g.groupby(["series", "day"]).event.transform("nunique").to_numpy()

        def loss(x):
            return -(w * yes * np.log(np.maximum(_softmax(x[0] * lm + x[1] * lf, event), 1e-9))).sum()
        out[int(slot)] = tuple(minimize(loss, [1.0, 0.1], method="Nelder-Mead").x)
    return out


def price(q, par):
    a, b = (np.array([par[s][i] for s in q.slot]) for i in (0, 1))
    return _softmax(a * np.log(q.mid.to_numpy()) + b * np.log(q.fcst.to_numpy()), q.event.to_numpy())
