"""The daily runner: the day cache, per-configuration checkpoints, the manifest and the grid.

Layout (``cache`` is one currency's cache directory, ``config.cache_dir(root, split, currency)``; ``out`` the results
root)::

    {cache}/manifest.json                      code hash, frozen cfg, currency, sizing.csv hash (once it exists)
    {cache}/fits/ {cache}/proxy/               hourly fits (``fits.hour_fit``)
    {cache}/day/{day}.pkl                      one day's ``DayInputs`` minus the ``DayMarket`` (``prepare``)
    {cache}/runs/{sizing8}/{cfg.key}/{day}.pkl one configuration's checkpoint after ``day``
    {out}/runs/{cfg.key}/{daily,fills,hedges}.parquet, counts.json (and probes.parquet)

Resuming: every checkpoint holds the day's results and the ``State`` after it, written atomically. A rerun loads the
checkpoints it finds and runs the missing days from the state of the day before, so a killed run continues and gives
the same frames as an uninterrupted one: the state is round-tripped through its pickle after every day, so both paths
continue from the same bytes. A checkpoint is valid only for the segment it was made in (the split's first day in the
run, whether the day was terminal, the probe times), because a split's first day starts flat.
"""

import hashlib
import json
import multiprocessing as mp
import pickle
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from volsurface import store

from optmm import config, fair, fits, flow, lock, market, markouts, quote, sim

DAY = pd.Timedelta(days=1)
HOUR = pd.Timedelta(hours=1)
MS = pd.Timedelta(milliseconds=1)
PRIOR_LOOKBACK = pd.Timedelta(days=7)
PRIOR_OFFSET = pd.Timedelta(hours=2)  # print_t starts at day - 2h; prior_last is the last print before that
MANIFEST = "manifest.json"


def _day(x) -> pd.Timestamp:
    return fits._utc(x).normalize()


def _days(days) -> list[pd.Timestamp]:
    out = [_day(d) for d in days]
    if any(b - a != DAY for a, b in zip(out, out[1:], strict=False)):
        raise ValueError("days must be consecutive UTC dates in ascending order")
    return out


def _check_day(day: pd.Timestamp, terminal: bool) -> None:
    """B's lock on everything one day reads (prints and candles from day - 2h, the fits to the next 00:00)."""
    lo, hi = day - PRIOR_OFFSET, market._day_end(day, terminal)
    lock.check(lo, max(hi, day + (23 * HOUR if terminal else DAY)))


def _is_terminal(day: pd.Timestamp, days: list) -> bool:
    """True if ``day`` is the last day of its split (it closes at 23:59:59 with the 23:00 fit and reads nothing
    later). Derived here, never taken from the caller; the forward split ends at the last of ``days``."""
    return day == lock.split_end(lock.split_of(day), last=days[-1]).normalize()


def _check_days(days: list) -> None:
    for d in days:
        _check_day(d, _is_terminal(d, days))


_CACHE_DIRS = ("fits", "proxy", "leaveout", "day", "runs")


def _atomic_write(f: Path, data: bytes) -> None:
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f"{f.name}.{mp.current_process().pid}.tmp")
    tmp.write_bytes(data)
    tmp.replace(f)


def _dump(f: Path, obj) -> bytes:
    blob = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    _atomic_write(f, blob)
    return blob


# ---------------------------------------------------------------- manifest

def _sha256(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def check_manifest(cache, clear: bool = False, sizing: Path | None = None, currency: str | None = None) -> None:
    """Pin the cache to the code and the frozen surface (and to ``currency`` when given, and to ``sizing`` once that
    file exists: ``prepare`` does not pin it, a later run does). Any mismatch raises RuntimeError. ``clear`` empties
    the cache first."""
    cache = Path(cache)
    if clear and cache.exists():
        shutil.rmtree(cache)
    cache.mkdir(parents=True, exist_ok=True)
    f = cache / MANIFEST
    want = {"code_sha256": config.code_sha256(), "frozen_cfg": repr(fits.FROZEN_CFG)}
    if currency is not None:
        want["currency"] = currency.upper()
    if sizing is not None and Path(sizing).exists():
        want["sizing_sha256"] = _sha256(sizing)
    if not f.exists():
        found = [d for d in _CACHE_DIRS if (cache / d).exists()]
        if found:  # pickles of unknown code: never adopt them under the current hash
            raise RuntimeError(f"{cache} holds {found} but no {MANIFEST}: rerun with --clear-cache")
    have = json.loads(f.read_text()) if f.exists() else {}
    bad = [k for k, v in want.items() if k in have and have[k] != v]
    if bad:
        raise RuntimeError(f"cache manifest mismatch on {bad} in {cache}: rerun with --clear-cache "
                           "(the code, the frozen surface, the currency or sizing.csv changed)")
    if not set(want) <= set(have):
        _atomic_write(f, json.dumps({**have, **want}, indent=1, sort_keys=True).encode())


# ---------------------------------------------------------------- the day cache

def _last_before(arr: np.ndarray, t: int) -> int | None:
    i = int(np.searchsorted(arr, t, side="left"))
    return int(arr[i - 1]) if i else None


def _seed_prior(currency: str, day: pd.Timestamp) -> dict[str, int]:
    """Last non-block print per instrument in [day - 2h - 7d, day - 2h), read backward (across a split edge)."""
    hi = day - PRIOR_OFFSET
    tr = flow.load_trades(currency, hi - PRIOR_LOOKBACK, hi - MS)
    return {} if tr.empty else flow.last_print(tr)


def _next_prior(prior: dict, print_t: dict, day: pd.Timestamp) -> dict[str, int]:
    """``prior_last`` of ``day``'s successor from ``day``'s: its prints before (day + 1d) - 2h, merged over the old
    entries and windowed to 7 days, which is what ``_seed_prior`` reads directly."""
    cut = int((day + DAY - PRIOR_OFFSET).value // 1_000_000)
    lo = cut - int(PRIOR_LOOKBACK.value // 1_000_000)
    out = dict(prior)
    for n, arr in print_t.items():
        t = _last_before(arr, cut)
        if t is not None:
            out[n] = t
    return {n: t for n, t in out.items() if t >= lo}


def _build_day(currency: str, day: pd.Timestamp, cache: Path, terminal: bool, prior: dict | None) -> dict:
    day = _day(day)
    lo, hi = day - PRIOR_OFFSET, market._day_end(day, terminal)
    tr = flow.load_trades(currency, lo, hi)
    dm = market.load_day(currency, day, cache, terminal)
    d0 = int(day.value // 1_000_000)
    cur = tr[tr["timestamp"] >= d0] if not tr.empty else tr
    orders = flow.build_orders(cur, include_combos=True)
    return {
        "terminal": terminal,
        "orders": orders,
        "mb": fair.mark_book(tr, dm, orders.names) if not tr.empty else
        fair.MarkBook(orders.names, [np.zeros(0, np.int64)] * len(orders.names), [np.zeros(0)] * len(orders.names)),
        "print_t": flow.print_times(tr) if not tr.empty else {},
        "prior_last": _seed_prior(currency, day) if prior is None else prior,
        "delivery": store.load_delivery(currency, day, day),
        "funding": store.load_funding(currency, day, hi),
    }


def _day_file(cache: Path, day: pd.Timestamp) -> Path:
    return Path(cache) / "day" / f"{day.date()}.pkl"


def _load_day_pickle(currency: str, day: pd.Timestamp, cache: Path, terminal: bool, prior: dict | None = None) -> dict:
    f = _day_file(cache, day)
    if f.exists():
        d = pickle.loads(f.read_bytes())
        if d["terminal"] == terminal:
            return d
    d = _build_day(currency, day, cache, terminal, prior)
    _dump(f, d)
    return d


def day_inputs(currency: str, day, cache, terminal: bool) -> sim.DayInputs:
    """One day's ``sim.DayInputs``, lock-checked before any read (a cached pickle included). Built and cached at
    ``{cache}/day/{day}.pkl`` if missing (or made for the other ``terminal``); the ``DayMarket`` is rebuilt from the
    cached hourly fits."""
    day, cache = _day(day), Path(cache)
    _check_day(day, terminal)
    check_manifest(cache, currency=currency)
    d = _load_day_pickle(currency, day, cache, terminal)
    dm = market.load_day(currency, day, cache, terminal)
    return sim.DayInputs(d["orders"], dm, d["mb"], d["print_t"], d["prior_last"], d["delivery"], d["funding"])


def _fit_worker(a) -> None:
    currency, H, cache = a
    fits.hour_fit(currency, H, cache)


def prepare(currency: str, days, cache, processes: int, split: str) -> None:
    """Build every hourly fit the days need, in parallel, then each day's cache in date order.

    Fits run from the first day's 23:00 before to ``lock.split_end(split, last=days[-1])`` floored to the hour (to the
    last day's next 00:00 if the days stop before the split end). ``prior_last`` is seeded from the 7 days before the
    first day, across a split edge, then carried in date order."""
    days, cache = _days(days), Path(cache)
    _check_days(days)
    check_manifest(cache, currency=currency)
    end = lock.split_end(split, last=days[-1])
    last_H = end.floor("h") if _is_terminal(days[-1], days) else days[-1] + DAY
    todo = [H for H in pd.date_range(days[0] - HOUR, last_H, freq="h")
            if not (cache / "fits" / f"{H:%Y%m%dT%H}.pkl").exists()]
    if todo:
        lock.check(todo[0] - DAY, last_H)  # a locked range fails here, before any worker starts
        args = [(currency, H, cache) for H in todo]
        if processes <= 1:
            for a in args:
                _fit_worker(a)
        else:
            with ProcessPoolExecutor(processes, mp_context=mp.get_context("spawn")) as ex:
                list(ex.map(_fit_worker, args, chunksize=max(1, len(args) // (4 * processes))))
    prior = None
    for day in days:
        terminal = _is_terminal(day, days)
        d = _load_day_pickle(currency, day, cache, terminal, prior)
        prior = _next_prior(d["prior_last"], d["print_t"], day)


# ---------------------------------------------------------------- counts

def sum_counts(cs) -> dict:
    """Sum per-day integer counts (nested dicts included) over days; ``n_days`` counts the days."""
    out: dict = {}

    def add(acc, c):
        for k, v in c.items():
            if isinstance(v, dict):
                add(acc.setdefault(k, {}), v)
            else:
                acc[k] = acc.get(k, 0) + int(v)

    n = 0
    for c in cs:
        add(out, c)
        n += 1
    out["n_days"] = n
    return out


def shares(total: dict) -> dict:
    """Shares as ratios of summed counts: quoted and each not-quoted reason over orders; the fair and underlying
    sources over quoted orders; stale reference and underlying hours over all hours (24 per day)."""
    orders, quoted, hours = total.get("orders", 0), total.get("quoted", 0), 24 * total.get("n_days", 0)

    def ratio(a, b):
        return a / b if b else float("nan")

    return {
        "quoted": ratio(quoted, orders),
        "not_quoted": {k: ratio(v, orders) for k, v in total.get("not_quoted", {}).items()},
        "src_fair": {k: ratio(v, quoted) for k, v in total.get("src_fair", {}).items()},
        "src_und": {k: ratio(v, quoted) for k, v in total.get("src_und", {}).items()},
        "stale_ref_hours": ratio(total.get("stale_ref_hours", 0), hours),
        "stale_und_hours": ratio(total.get("stale_und_hours", 0), hours),
        "no_fit_hours": ratio(total.get("no_fit_hours", 0), hours),
    }


# ---------------------------------------------------------------- one configuration

def sizing_sha(qcfg: quote.QuoteCfg) -> str:
    """Hash of the sizing a run used (Q, V_ref, G_ref, position limit; h and kappa come from the SimCfg)."""
    s = json.dumps([qcfg.Q, list(qcfg.V_ref), qcfg.G_ref, qcfg.pos_lim])
    return hashlib.sha256(s.encode()).hexdigest()


def _tag(days: list, i: int, terminal: bool, probes_key: str) -> tuple:
    """What a checkpoint is valid for: the day, its segment (the split's first day in the run: a split starts flat),
    whether it is terminal and the probe times."""
    j = i
    while j > 0 and lock.split_of(days[j - 1]) == lock.split_of(days[i]):
        j -= 1
    return (str(days[i].date()), str(days[j].date()), terminal, probes_key)


def _write_parquet(df: pd.DataFrame, f: Path) -> None:
    f.parent.mkdir(parents=True, exist_ok=True)
    df = df.copy()
    for c in df.columns:
        if df[c].map(lambda v: isinstance(v, tuple)).any():
            df[c] = df[c].map(list)
    tmp = f.with_name(f"{f.name}.{mp.current_process().pid}.tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(f)


def run_config(cfg: sim.SimCfg, qcfg: quote.QuoteCfg, days, cache, out, terminal_day, probes=None) -> pd.DataFrame:
    """Run one configuration over ``days`` (consecutive) and return its daily rows.

    Checkpoints go to ``{cache}/runs/{sizing8}/{cfg.key}/{day}.pkl``; days with a valid checkpoint are not rerun. A
    split's first day starts flat. A split's last day is terminal (23:59:59, the 23:00 fit, nothing later read); that is
    derived per day (``_is_terminal``) and ``terminal_day`` is accepted for compatibility but ignored. ``probes``
    (ms) are recorded on every day they fall in. Writes ``{out}/runs/{cfg.key}/`` ``daily``, ``fills``, ``hedges``
    (and ``probes``) parquet files and ``counts.json`` (sums over days and their shares)."""
    days, cache, out = _days(days), Path(cache), Path(out)
    _check_days(days)
    check_manifest(cache, currency=cfg.currency)
    probe_ms = None if probes is None else sorted(int(p) for p in probes)
    pkey = hashlib.sha256(json.dumps(probe_ms).encode()).hexdigest()[:12] if probe_ms is not None else ""
    ck_dir = cache / "runs" / sizing_sha(qcfg)[:8] / cfg.key
    state, results = None, []
    for i, day in enumerate(days):
        terminal = _is_terminal(day, days)
        tag = _tag(days, i, terminal, pkey)
        f = ck_dir / f"{day.date()}.pkl"
        ck = pickle.loads(f.read_bytes()) if f.exists() else None
        if ck is not None and ck["tag"] == tag:
            state, res = ck["state"], ck["result"]
        else:
            if state is None or tag[1] == tag[0]:  # a segment's first day starts flat
                state = sim.new_state(cfg, qcfg)
            inp = day_inputs(cfg.currency, day, cache, terminal)
            state, res = sim.run_day(day, inp, cfg, qcfg, state, terminal, probe_ms)
            blob = _dump(f, {"tag": tag, "state": state, "result": res})
            ck = pickle.loads(blob)  # continue from the pickled bytes, as a resumed run does
            state, res = ck["state"], ck["result"]
        results.append(res)
    daily = pd.concat([r.daily for r in results], ignore_index=True)
    fl = pd.concat([r.fills for r in results], ignore_index=True)
    fl = fl.sort_values(["t_ms", "oid"], kind="stable", ignore_index=True)
    hedges = pd.concat([r.hedges for r in results], ignore_index=True)
    total = sum_counts(r.counts for r in results)
    d = out / "runs" / cfg.key
    _write_parquet(daily, d / "daily.parquet")
    _write_parquet(fl, d / "fills.parquet")
    _write_parquet(hedges, d / "hedges.parquet")
    if probe_ms is not None:
        _write_parquet(pd.concat([r.probes for r in results], ignore_index=True), d / "probes.parquet")
    _atomic_write(d / "counts.json", json.dumps({"total": total, "shares": shares(total),
                                                 "days": {str(x.date()): r.counts for x, r in
                                                          zip(days, results, strict=True)}},
                                                indent=1).encode())
    return daily


def _grid_worker(a):
    cfg, qcfg, days, cache, out = a
    return run_config(cfg, qcfg, days, cache, out, None)


def run_grid(cfgs, qcfg_of, days, cache, out, processes: int) -> pd.DataFrame:
    """``run_config`` for every configuration, one per spawn process; the daily rows of all of them with a ``key``
    column. ``qcfg_of(cfg)`` is called here, in the parent."""
    days, cache = _days(days), Path(cache)
    cfgs = list(cfgs)
    for c in cfgs:
        check_manifest(cache, currency=c.currency)
    jobs = [(c, qcfg_of(c), days, cache, out) for c in cfgs]
    if processes <= 1 or len(jobs) <= 1:
        res = [_grid_worker(j) for j in jobs]
    else:
        with ProcessPoolExecutor(processes, mp_context=mp.get_context("spawn")) as ex:
            res = list(ex.map(_grid_worker, jobs))
    return pd.concat([r.assign(key=c.key) for r, c in zip(res, cfgs, strict=True)], ignore_index=True)


# ---------------------------------------------------------------- markouts

def run_markouts(fills: pd.DataFrame, currency: str, cache, split: str, leaveout: bool) -> pd.DataFrame:
    """``markouts.compute`` of ``fills`` sorted by time, one day at a time (the forward split in one piece: its end is
    its last fill's day). ``attrs["truncated"]`` is the sum of the days' counts, since a concat drops attrs."""
    check_manifest(cache, currency=currency)
    fills = fills.sort_values(["t_ms", "oid"], kind="stable")
    if fills.empty:
        return markouts.compute(fills, currency, cache, split, leaveout)
    day = fills["t_ms"].to_numpy(np.int64) // 86_400_000
    parts = [fills] if split == "forward" else [fills[day == d] for d in np.unique(day)]
    res = [markouts.compute(p, currency, cache, split, leaveout) for p in parts]
    out = pd.concat(res)
    out.attrs["truncated"] = sum(int(r.attrs["truncated"]) for r in res)
    return out
