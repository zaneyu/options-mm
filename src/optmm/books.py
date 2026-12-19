"""The forward recorder's Deribit option books, and the fill-rule checks against them (Goal 5).

A's ``record-books`` service writes ``{BOOKS_ROOT}/forward/books/{CUR}/{day}.jsonl.gz`` every 5 minutes from
2026-12-19: one JSON line per snapshot, ``{"ts": ms, "options": [get_book_summary_by_currency rows], "perp": ...,
"futures": [...]}``, each line its own gzip member. ``bid_price`` / ``ask_price`` are Deribit's best bid and ask in
coin (null for an empty side), ``mark_iv`` is in percent, as Deribit publishes them.

The checks (a sanity check of the fill rule, not a calibration):

- ``beat_share``: the share of simulated fills whose price beat the best bid (a buy) or best ask (a sell) of the
  last snapshot at or before the fill;
- ``inside``: per probe (the phantom quote in force at a snapshot time), whether each phantom side was strictly
  inside the recorded best bid/ask;
- ``fill_rate_inside``: the share of inside (probe, side) instances that got a fill on that side within the next
  snapshot period;
- ``missed_flow_upper``: share inside x (1 - fill rate given inside), an upper bound on the missed flow;
- ``mid_offset``: the recorded mid's IV minus the ssvi reference IV, in vol points, by expiry bucket.

**Fetch lag.** The recorder floors ``ts`` to the 5-minute boundary and fetches the books a few seconds after it
(BTC first, then ETH), so a snapshot stamped ``ts`` shows the book of a moment slightly later than ``ts``: an event in
those seconds is compared with a book fetched just after it. Negligible for a sanity check; not corrected.

**Gaps.** ``load_books`` counts the snapshots it read per day against the expected 288 (fewer on a day the range cuts)
and records the short days, and the days a gzip error cut (``"mid"``: a corrupt member inside the file, read stops
there; ``"tail"``: a truncated last member, normal while the recorder appends), in ``attrs["days"]`` / ``attrs["gaps"]``.

A book side that is null or non-positive is missing. A snapshot older than ``MAX_AGE_MS`` (one recorder period)
is not used: an event without a fresh snapshot is left out of the share it would enter.
"""

import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from volsurface import instruments, snapshot

from optmm import config, fits, lock, market

BOOKS_ROOT = Path.home() / "vol-surface-data"
PERIOD_MS = 300_000
MAX_AGE_MS = PERIOD_MS
YEAR_MS = 365 * 86_400_000
K_MAX = 0.35
COLS = ["ts", "instrument_name", "bid_price", "ask_price", "mark_price", "mark_iv", "underlying_price"]
NUM = COLS[2:]


def _lines(f: Path) -> tuple[list[str], str | None]:
    """Complete lines of a gzip file of concatenated members (the recorder appends one per snapshot), and how a gzip
    error cut it: None, ``"tail"`` (the last member is truncated: a file being appended) or ``"mid"`` (a corrupt
    member; nothing after it is read)."""
    data, out, err = Path(f).read_bytes(), [], None
    while data:
        d = zlib.decompressobj(31)
        try:
            chunk = d.decompress(data)
        except zlib.error:
            err = "mid"
            break
        if not d.eof:
            err = "tail"
            break
        out.append(chunk)
        data = d.unused_data
    text = b"".join(out).decode("utf-8", errors="replace")
    return [ln for ln in text.splitlines(keepends=True) if ln.endswith("\n")], err


def _expected(lo_ms: int, hi_ms: int) -> int:
    """Recorder boundaries (multiples of ``PERIOD_MS``) in [lo_ms, hi_ms]."""
    return max(0, hi_ms // PERIOD_MS - -(-lo_ms // PERIOD_MS) + 1)


def load_books(currency: str, start, end, root=BOOKS_ROOT) -> pd.DataFrame:
    """The option rows of every snapshot with ``ts`` (ms) in [start, end], lock-checked per day before it is read.

    Columns ``COLS``; prices as recorded (coin), null sides and fields as NaN. Missing day files are skipped, as is a
    line that does not parse (the tail of a file being appended). ``attrs["days"]``: per day, ``n`` snapshots read
    in range, ``expected`` (288 on a whole day), ``gzip_error`` (None, "tail", "mid") and ``file`` (exists);
    ``attrs["gaps"]``: the days with ``n < expected`` or a gzip error."""
    s, e = fits._utc(start), fits._utc(end)
    s_ms, e_ms = int(s.value // 1_000_000), int(e.value // 1_000_000)
    frames, days = [], []
    for day in pd.date_range(s.normalize(), e.normalize(), freq="D"):
        lock.check(day, day + pd.Timedelta(days=1, milliseconds=-1))
        d0 = int(day.value // 1_000_000)
        rec = {"day": str(day.date()), "n": 0, "expected": _expected(max(d0, s_ms), min(d0 + 86_400_000 - 1, e_ms)),
               "gzip_error": None, "file": False}
        days.append(rec)
        f = Path(root) / "forward" / "books" / currency.upper() / f"{day.date()}.jsonl.gz"
        if not f.is_file():
            continue
        rec["file"] = True
        lines, rec["gzip_error"] = _lines(f)
        seen = set()
        for ln in lines:
            try:
                snap = json.loads(ln)
            except ValueError:
                continue
            t = int(snap["ts"])
            if not s_ms <= t <= e_ms or not snap.get("options"):
                continue
            seen.add(t)
            o = pd.DataFrame(snap["options"]).reindex(columns=COLS[1:])
            frames.append(o.assign(ts=t))
        rec["n"] = len(seen)
    if not frames:
        df = pd.DataFrame({c: pd.Series(dtype=np.int64 if c == "ts" else object if c == "instrument_name"
                                        else float) for c in COLS})
    else:
        df = pd.concat(frames, ignore_index=True)[COLS]
        df[NUM] = df[NUM].apply(pd.to_numeric, errors="coerce").astype(float)
        df["ts"] = df["ts"].astype(np.int64)
        df = df.sort_values(["ts", "instrument_name"], kind="stable", ignore_index=True)
    df.attrs["days"] = days
    df.attrs["gaps"] = [r for r in days if r["n"] < r["expected"] or r["gzip_error"]]
    return df


def _best(books: pd.DataFrame) -> pd.DataFrame:
    """``ts``, ``instrument_name``, ``best_bid``, ``best_ask`` (NaN for a missing side), sorted for merge_asof."""
    b = books[["ts", "instrument_name"]].copy()
    for side, col in (("best_bid", "bid_price"), ("best_ask", "ask_price")):
        v = books[col].to_numpy(float)
        b[side] = np.where(v > 0, v, np.nan)
    b["ts"] = b["ts"].astype(np.int64)
    return b.sort_values("ts", kind="stable")


def _asof(events: pd.DataFrame, t_col: str, name_col: str, books: pd.DataFrame) -> pd.DataFrame:
    """``events`` (original order) with ``best_bid``, ``best_ask`` and ``book_ts`` of the last snapshot of the same
    instrument at or before ``t_col``, at most ``MAX_AGE_MS`` old (NaN without one)."""
    ev = events.reset_index(drop=True).assign(_row=lambda d: np.arange(len(d)), _t=lambda d: d[t_col].astype(np.int64),
                                              _name=lambda d: d[name_col].astype(str))
    bk = _best(books).rename(columns={"ts": "_t", "instrument_name": "_name"})
    bk = bk.assign(book_ts=bk["_t"], _name=bk["_name"].astype(str))
    m = pd.merge_asof(ev.sort_values("_t", kind="stable"), bk, on="_t", by="_name", direction="backward",
                      tolerance=MAX_AGE_MS)
    return m.sort_values("_row", kind="stable").drop(columns=["_row", "_t", "_name"]).reset_index(drop=True)


def beat_counts(fills: pd.DataFrame, books: pd.DataFrame) -> tuple[int, int]:
    """``(beat, n)`` for ``beat_share``: n counts the fills with a fresh snapshot whose side of the book exists."""
    if fills.empty:
        return 0, 0
    m = _asof(fills, "t_ms", "inst", books)
    buy = m["our_side"].to_numpy() > 0
    ref = np.where(buy, m["best_bid"].to_numpy(float), m["best_ask"].to_numpy(float))
    px = m["price"].to_numpy(float)
    ok = np.isfinite(ref)
    beat = np.where(buy, px > ref, px < ref)
    return int(beat[ok].sum()), int(ok.sum())


def beat_share(fills: pd.DataFrame, books: pd.DataFrame) -> float:
    """Share of fills whose price beat the last snapshot at or before them: a buy (``our_side`` +1) beats if its
    price > the best bid, a sell if its price < the best ask. ``fills`` carry the instrument name in ``inst`` (as
    the sim writes them). Fills without a fresh snapshot, or whose side of the book is missing, are left out; NaN
    if none is left."""
    k, n = beat_counts(fills, books)
    return k / n if n else float("nan")


def inside(probes: pd.DataFrame, books: pd.DataFrame) -> pd.DataFrame:
    """``probes`` (ts, instrument_name, bid, ask: the phantom quote at a snapshot time, NaN on a side not resting)
    with ``best_bid``, ``best_ask`` of the matching snapshot and the bools ``inside_bid`` / ``inside_ask``
    (best_bid < price < best_ask) and ``missing_side`` (the book lacks a side, or there is no fresh snapshot). A
    row missing a side is never inside; the caller counts those rows and leaves them out of the shares."""
    m = _asof(probes, "ts", "instrument_name", books)
    bb, ba = m["best_bid"].to_numpy(float), m["best_ask"].to_numpy(float)
    miss = ~(np.isfinite(bb) & np.isfinite(ba))
    with np.errstate(invalid="ignore"):
        for side in ("bid", "ask"):
            p = m[side].to_numpy(float)
            m[f"inside_{side}"] = ~miss & (bb < p) & (p < ba)
    m["missing_side"] = miss
    return m


def side_counts(ins: pd.DataFrame) -> dict:
    """Per side: probes with that phantom side resting and a two-sided book (``n``), how many were inside, and the
    share; ``pooled`` over both sides; ``missing_side`` rows (left out)."""
    out = {"probes": int(len(ins)), "missing_side": int(ins["missing_side"].sum())}
    n_all = k_all = 0
    for side in ("bid", "ask"):
        q = ins[side].notna().to_numpy() & ~ins["missing_side"].to_numpy(bool)
        n, k = int(q.sum()), int(ins[f"inside_{side}"].to_numpy(bool)[q].sum())
        out[side] = {"n": n, "inside": k, "share": k / n if n else float("nan")}
        n_all, k_all = n_all + n, k_all + k
    out["pooled"] = {"n": n_all, "inside": k_all, "share": k_all / n_all if n_all else float("nan")}
    return out


def fill_rate_inside(inside: pd.DataFrame, fills: pd.DataFrame, window_ms=300_000) -> float:
    """Share of the inside (probe, side) instances with a fill on that instrument and side (``our_side`` +1 for the
    bid, -1 for the ask) in [ts, ts + window_ms); NaN if nothing was inside."""
    by: dict = {}
    if not fills.empty:
        for (name, side), g in fills.groupby([fills["inst"].astype(str), np.sign(fills["our_side"]).astype(int)]):
            by[(name, int(side))] = np.sort(g["t_ms"].to_numpy(np.int64))
    n = hit = 0
    for side, sgn in (("bid", 1), ("ask", -1)):
        r = inside[inside[f"inside_{side}"].to_numpy(bool)]
        n += len(r)
        for name, g in r.groupby(r["instrument_name"].astype(str)):
            ft = by.get((name, sgn))
            if ft is None:
                continue
            t = g["ts"].to_numpy(np.int64)
            hit += int((np.searchsorted(ft, t + int(window_ms), "left") > np.searchsorted(ft, t, "left")).sum())
    return hit / n if n else float("nan")


def missed_flow_upper(share_inside: float, fill_rate: float) -> float:
    """Upper bound on the missed flow: share inside x (1 - fill rate given inside)."""
    return float(share_inside) * (1.0 - float(fill_rate))


def mid_offset(books: pd.DataFrame, fit_at, dm_at) -> pd.DataFrame:
    """Mid IV minus the ssvi reference IV in vol points (signed, mid - ssvi), by expiry bucket and over all.

    Per two-sided book row: the forward F at the snapshot time from ``dm_at(ts)`` (a ``DayMarket``; B's quote
    forward, ``market.forwards``); the mid's IV inverted on the OTM leg at F (A's ``snapshot._otm_iv``, as the mark
    IVs); the reference IV ``fits.ssvi_iv(fit_at(ts), expiry, K, beyond="nan")`` (sticky strike, NaN past the
    fitted range). In scope only: 2 d <= T <= 120 d, |ln(K / F)| <= 0.35. Rows ``bucket`` "0", "1", "2", "all" with
    ``n``, ``n_ts``, ``mean_vp``, ``median_vp``, ``sd_vp``."""
    b = books[(books["bid_price"] > 0) & (books["ask_price"] > 0)]
    parts = []
    for t, g in b.groupby("ts"):
        t = int(t)
        fit, dm = fit_at(t), dm_at(t)
        if fit is None or dm is None or fit.params is None:
            continue
        parsed = [instruments.parse(n) for n in g["instrument_name"]]
        e = np.array([int(p.expiry.value // 1_000_000) for p in parsed], dtype=np.int64)
        K = np.array([p.strike for p in parsed], dtype=float)
        kind = np.array([p.kind for p in parsed])
        F, _ = market.forwards(dm, np.full(len(e), t, np.int64), e)
        T = (e - t) / YEAR_MS
        with np.errstate(divide="ignore", invalid="ignore"):
            k = np.log(K / F)
        bucket = np.array([config.bucket(x) for x in T])
        ok = np.isfinite(F) & (F > 0) & (bucket >= 0) & ~np.array([config.T_lt_2d(x) for x in T]) & \
            (np.abs(k) <= K_MAX)
        if not ok.any():
            continue
        mid = (g["bid_price"].to_numpy(float) + g["ask_price"].to_numpy(float)) / 2
        sig = np.full(len(e), np.nan)
        sig[ok] = snapshot._otm_iv(mid[ok], F[ok], K[ok], T[ok], kind[ok])[0]
        ref = np.full(len(e), np.nan)
        for ex in np.unique(e[ok]):
            j = ok & (e == ex)
            ref[j] = fits.ssvi_iv(fit, int(ex), K[j], beyond="nan")
        d = (sig - ref) * 100.0
        keep = ok & np.isfinite(d)
        parts.append(pd.DataFrame({"ts": t, "bucket": bucket[keep], "vp": d[keep]}))
    rows = []
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame({"ts": [], "bucket": [], "vp": []})
    for name, sel in [*((str(i), df["bucket"] == i) for i in range(3)), ("all", np.ones(len(df), bool))]:
        v = df.loc[sel, "vp"].to_numpy(float)
        rows.append({"bucket": name, "n": len(v), "n_ts": int(df.loc[sel, "ts"].nunique()),
                     "mean_vp": float(v.mean()) if len(v) else float("nan"),
                     "median_vp": float(np.median(v)) if len(v) else float("nan"),
                     "sd_vp": float(v.std(ddof=1)) if len(v) >= 2 else float("nan")})
    return pd.DataFrame(rows)
