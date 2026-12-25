"""Download temperature markets, hourly quotes, trades and National Blend forecasts. No login is needed.

    python -m weather.fetch markets
    python -m weather.fetch candles --start 2024-01-01 --end 2025-12-31
    python -m weather.fetch trades  --start 2024-01-01 --end 2025-12-31
    python -m weather.fetch blend
    python -m weather.fetch climate

Files go to $WEATHER_DATA (default ~/weather-data) and finished ones are skipped, so a stopped run can be restarted.
"""
import argparse
import concurrent.futures as cf
import io
import json
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

from weather.cities import CITIES

DATA = Path(os.environ.get("WEATHER_DATA", Path.home() / "weather-data"))
KALSHI = "https://api.elections.kalshi.com/trade-api/v2"
MOS = "https://mesonet.agron.iastate.edu/cgi-bin/request/mos.py"
RATE = float(os.environ.get("KALSHI_RATE", 4))  # requests a second, over all threads
_lock, _next = threading.Lock(), [0.0]


def _wait():
    with _lock:
        now = time.monotonic()
        t = max(now, _next[0])
        _next[0] = t + 1 / RATE
    time.sleep(max(0, t - now))


def get(path, tries=20, **q):
    url = KALSHI + path + ("?" + urllib.parse.urlencode(q) if q else "")
    for i in range(tries):
        _wait()
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            err = e
        except (OSError, ValueError) as e:
            err = e
        time.sleep(min(20, 1.5**i))
    raise RuntimeError(f"{url}: {err}")


def pages(path, key, **q):
    cursor = ""
    while True:
        d = get(path, limit=1000, **q, **({"cursor": cursor} if cursor else {}))
        if not d:
            return
        yield from d.get(key) or []
        cursor = d.get("cursor")
        if not cursor:
            return


def markets():
    """One row per market. Older ones sit behind /historical, recent ones do not; both are read and merged."""
    keep = ["ticker", "event_ticker", "open_time", "close_time", "settlement_ts", "strike_type", "floor_strike",
            "cap_strike", "result", "expiration_value", "volume_fp", "status", "rules_primary"]
    for series in CITIES:
        out = DATA / "markets" / f"{series}.parquet"
        out.parent.mkdir(parents=True, exist_ok=True)
        rows = {m["ticker"]: ("historical", m) for m in pages("/historical/markets", "markets", series_ticker=series)}
        for m in pages("/markets", "markets", series_ticker=series, status="settled"):
            rows.setdefault(m["ticker"], ("live", m))
        df = pd.DataFrame([{**{k: m.get(k) for k in keep}, "source": s} for s, m in rows.values()])
        for c in ("open_time", "close_time", "settlement_ts"):
            df[c] = pd.to_datetime(df[c], utc=True, format="ISO8601")
        for c in ("floor_strike", "cap_strike", "volume_fp"):
            df[c] = pd.to_numeric(df[c])
        df["day"] = pd.to_datetime(df.event_ticker.str.split("-").str[1], format="%y%b%d", errors="coerce")
        odd = df.day.isna()
        if odd.any():
            print(series, "dropped", int(odd.sum()), "markets without a date:", list(df.ticker[odd])[:3])
        df = df[~odd]
        df["series"] = series
        df.to_parquet(out)
        print(series, len(df), df.day.min().date(), df.day.max().date(), flush=True)


def _chunks(start, end):
    """Work units: one series and month. $WEATHER_SERIES limits the series, to split the work between machines."""
    for series in os.environ.get("WEATHER_SERIES", " ".join(CITIES)).split():
        p = DATA / "markets" / f"{series}.parquet"
        m = pd.read_parquet(p, columns=["ticker", "day", "open_time", "close_time", "source", "volume_fp"])
        m = m[(m.day >= start) & (m.day <= end)]
        for month, g in m.groupby(m.day.dt.strftime("%Y-%m")):
            yield series, month, g


def _rows(ticker, sticks):
    def f(c, k, j):
        box = c.get(k) or {}
        v = box.get(j, box.get(j + "_dollars"))
        return None if v is None else float(v)
    return [(ticker, c["end_period_ts"], f(c, "yes_bid", "close"), f(c, "yes_ask", "close"),
             float(c.get("volume") or c.get("volume_fp") or 0)) for c in sticks or []]


def _candles(rows):
    """Hourly closing quotes. Archived markets come one at a time, recent ones in batches."""
    a, b = min(int(r.open_time.timestamp()) for r in rows), max(int(r.close_time.timestamp()) for r in rows) + 3600
    q = dict(start_ts=a, end_ts=b, period_interval=60)
    if rows[0].source == "historical":
        d = get(f"/historical/markets/{rows[0].ticker}/candlesticks", **q)
        return _rows(rows[0].ticker, (d or {}).get("candlesticks"))
    d = get("/markets/candlesticks", market_tickers=",".join(r.ticker for r in rows), **q)
    return [x for m in d["markets"] for x in _rows(m["market_ticker"], m["candlesticks"])]


def _trades(rows):
    r, = rows
    if not r.volume_fp:
        return []
    path = "/historical/trades" if r.source == "historical" else "/markets/trades"
    return [(r.ticker, t["created_time"], float(t["yes_price_dollars"]), float(t["count_fp"]), t["taker_side"] == "yes",
             bool(t.get("is_block_trade"))) for t in pages(path, "trades", ticker=r.ticker)]


SPECS = {
    "candles": (_candles, ["ticker", "ts", "bid", "ask", "volume"]),
    "trades": (_trades, ["ticker", "time", "price", "count", "taker_yes", "block"]),
}


def per_market(kind, start, end):
    fn, cols = SPECS[kind]
    with cf.ThreadPoolExecutor(12) as ex:
        for series, month, g in _chunks(start, end):
            out = DATA / kind / f"{series}-{month}.parquet"
            if out.exists():
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            rows, work = list(g.sort_values("day").itertuples()), []
            for r in rows:
                if kind == "candles" and r.source == "live" and work and work[-1][0].source == "live" \
                        and len(work[-1]) < 24:
                    work[-1].append(r)
                else:
                    work.append([r])
            rows = [x for part in ex.map(fn, work) for x in part]
            df = pd.DataFrame(rows, columns=cols)
            if kind == "trades":
                df["time"] = pd.to_datetime(df.time, utc=True, format="ISO8601")
            tmp = out.with_suffix(".tmp")
            df.to_parquet(tmp)
            tmp.rename(out)
            print(kind, series, month, len(g), len(df), flush=True)


def blend(start=2022, end=2026):
    """National Blend of Models station bulletins: the maximum or minimum (txn) and its standard deviation (xnd)."""
    for station in sorted({c.station for c in CITIES.values()}):
        for year in range(start, end + 1):
            for a, b in ((f"{year}-01-01", f"{year}-07-01"), (f"{year}-07-01", f"{year + 1}-01-01")):
                out = DATA / "blend" / f"{station}-{a[:7]}.parquet"
                if out.exists():
                    continue
                out.parent.mkdir(parents=True, exist_ok=True)
                q = urllib.parse.urlencode(dict(station=station, model="NBS", sts=a + "T00:00Z", ets=b + "T00:00Z",
                                                format="csv"))
                for i in range(12):
                    time.sleep(3 + 10 * i)
                    try:
                        with urllib.request.urlopen(f"{MOS}?{q}", timeout=300) as r:
                            text = r.read().decode()
                        if text.startswith("runtime"):
                            break
                    except OSError as e:
                        print("retry", station, a, e, flush=True)
                else:
                    raise RuntimeError(f"no forecast for {station} {a}")
                df = pd.read_csv(io.StringIO(text), usecols=["runtime", "ftime", "station", "txn", "xnd", "tmp", "tsd"])
                df["runtime"], df["ftime"] = pd.to_datetime(df.runtime, utc=True), pd.to_datetime(df.ftime, utc=True)
                df.to_parquet(out)
                print("blend", station, a, len(df), flush=True)


def climate(start=2022, end=2026):
    """The daily high in the National Weather Service climate report, which is what these contracts settle on."""
    for station in sorted({c.station for c in CITIES.values()}):
        rows = []
        for year in range(start, end + 1):
            time.sleep(2)
            url = f"https://mesonet.agron.iastate.edu/json/cli.py?station={station}&year={year}"
            with urllib.request.urlopen(url, timeout=120) as r:
                rows += [(station, d["valid"], d["high"]) for d in json.load(r)["results"]]
        df = pd.DataFrame(rows, columns=["station", "day", "high"])
        df["day"], df["high"] = pd.to_datetime(df.day), pd.to_numeric(df.high, errors="coerce")
        out = DATA / "climate" / f"{station}.parquet"
        out.parent.mkdir(parents=True, exist_ok=True)
        df.dropna().to_parquet(out)
        print("climate", station, len(df), int(df.high.isna().sum()), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["markets", "candles", "trades", "blend", "climate"])
    ap.add_argument("--start", default="2024-01-01")
    ap.add_argument("--end", default="2025-12-31")
    a = ap.parse_args()
    if a.what == "markets":
        markets()
    elif a.what == "blend":
        blend()
    elif a.what == "climate":
        climate()
    else:
        per_market(a.what, pd.Timestamp(a.start), pd.Timestamp(a.end))
