"""One row per contract and decision time: the quote then, the forecast then, and how the contract settled."""
import pandas as pd

from weather.cities import CITIES
from weather.fair import RUNS, bulletins, calibrate
from weather.fetch import DATA
from weather.model import hourly


def _read(kind, series=None, start=None, end=None):
    files = sorted((DATA / kind).glob("*.parquet"))
    if series:
        files = [f for f in files if f.stem.split("-")[0] in series]
    if start:
        files = [f for f in files if start <= f.stem[-7:] <= end]
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def markets(start, end):
    """Settled contracts with a day in [start, end]. `start` and `end` are the only way in: nothing later is read out."""
    m = _read("markets")
    m = m[(m.day >= start) & (m.day <= end) & m.result.isin(["yes", "no"])]
    m = m.copy()
    # For a few weeks of early 2025 the source lost the label of every winning bracket, so skipping blanks would leak the
    # result. The ticker carries the same label: B55.5 is 55 to 56, T is one of the two open ends.
    blank = m.strike_type.isna()
    code = m.ticker[blank].str.rsplit("-").str[-1]
    x, inner = code.str[1:].astype(float), code.str[0] == "B"
    other = m[~blank].groupby(["series", "day"]).strike_type.agg(set)
    ends = pd.Series(["greater" if "greater" not in other[(s, d)] else "less" for s, d in
                      zip(m.series[blank], m.day[blank], strict=True)], index=code.index, dtype=object)
    m.loc[blank, "strike_type"] = ends.where(~inner, "between")
    m.loc[blank, "floor_strike"] = (x - 0.5).where(inner, x.where(ends == "greater"))
    m.loc[blank, "cap_strike"] = (x + 0.5).where(inner, x.where(ends == "less"))
    m = m[m.strike_type.isin(["greater", "less", "between"])]
    m["yes"] = (m.result == "yes").astype(float)
    m["station"] = m.series.map(lambda s: CITIES[s].station)
    return m.drop(columns=["rules_primary", "result", "status", "expiration_value"])


def forecasts():
    blend, climate = _read("blend"), _read("climate").drop_duplicates(["station", "day"])
    return {run: calibrate(bulletins(blend, run), climate) for run in RUNS}


def load(start, end):
    """Hourly strips with the forecast of the hour, and the trades, for days in [start, end]."""
    m = markets(start, end)
    m["day_ts"] = (m.day - pd.Timestamp("1970-01-01")).dt.total_seconds() - m.series.map(
        lambda s: CITIES[s].utc) * 3600
    g = m.groupby(["series", "day"])
    m["brackets"] = g.ticker.transform("size")
    m = m[g.yes.transform("sum") == 1]  # exactly one winner, or the strip is incomplete or was voided
    c, t = (_read(k, start=start[:7], end=end[:7]) for k in ("candles", "trades"))
    t = t[t.ticker.isin(m.ticker)]
    cols = ["ticker", "series", "station", "day", "day_ts", "yes", "strike_type", "floor_strike", "cap_strike",
            "brackets"]
    fc = forecasts()
    days = m[["station", "day"]].drop_duplicates()
    for run, f in fc.items():
        have = days.merge(f[["station", "day"]], how="left", indicator=True)
        share = have._merge.eq("both").groupby(have.day.dt.to_period("M")).mean()
        if (share < 0.9).any():
            raise ValueError(f"{run} forecasts are missing for {share[share < 0.9].round(2).to_dict()}")
    return hourly(c, m[cols], fc), t, m


def resting(t, m):
    """What everybody who had an order resting earned, per trade that really happened, held to settlement."""
    t = t[~t.block].merge(m[["ticker", "series", "day", "yes"]], on="ticker")
    edge = (t.price - t.yes).where(t.taker_yes, t.yes - t.price)
    return t.assign(size=t["count"], pnl=edge * t["count"], sell=t.taker_yes)
