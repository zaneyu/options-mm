"""Taker orders rebuilt from public prints, and the per-instrument listing test.

Never reads ``iv`` or ``mark_price``. Blocks are dropped; combo and non-combo prints never merge into one order.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from volsurface import instruments, store

from optmm import lock

LOOKBACK_MS = 7 * 86_400_000


def trade_id_int(tid: str) -> int:
    """Trailing digits of a Deribit trade_id (``"ETH-238177307"`` -> 238177307)."""
    s = str(tid)
    i = len(s)
    while i > 0 and s[i - 1].isdigit():
        i -= 1
    return int(s[i:])


@dataclass(frozen=True)
class Orders:
    """Taker orders sorted by (t_ms, oid). Prints are CSR (``offsets``, ``px``, ``amt``, ``tid``), best-first for the taker.

    ``inst`` indexes ``names``/``expiry`` (ms since epoch)/``strike``/``kind`` ("C"/"P"). ``side`` is +1 for a taker buy.
    """

    t_ms: np.ndarray
    oid: np.ndarray
    inst: np.ndarray
    side: np.ndarray
    total: np.ndarray
    combo: np.ndarray
    offsets: np.ndarray
    px: np.ndarray
    amt: np.ndarray
    tid: np.ndarray
    names: tuple
    expiry: np.ndarray
    strike: np.ndarray
    kind: np.ndarray


def _non_block(trades: pd.DataFrame) -> pd.DataFrame:
    return trades[trades["block_trade_id"].isna()] if "block_trade_id" in trades.columns else trades


def build_orders(trades: pd.DataFrame, include_combos: bool = False) -> Orders:
    df = _non_block(trades)
    combo = df["combo_id"].notna().to_numpy() if "combo_id" in df.columns else np.zeros(len(df), bool)
    if not include_combos:
        df, combo = df[~combo], combo[~combo]
    names = tuple(sorted(df["instrument_name"].unique()))
    parsed = [instruments.parse(n) for n in names]
    n = len(df)
    code = pd.Categorical(df["instrument_name"], categories=names).codes.astype(np.int64)
    t = df["timestamp"].to_numpy(np.int64)
    side = np.where(df["direction"].to_numpy() == "buy", 1, -1).astype(np.int64)
    px = df["price"].to_numpy(float)
    amt = df["amount"].to_numpy(float)
    tids = df["trade_id"].astype(str).to_numpy()
    tint = np.array([trade_id_int(x) for x in tids], dtype=np.int64)
    # rows grouped by (inst, side, t, combo), best price first for the taker, then trade id
    r = np.lexsort((tint, side * px, combo, t, side, code))
    code, t, side, px, amt, tids, tint, combo = (a[r] for a in (code, t, side, px, amt, tids, tint, combo))
    if n:
        change = np.r_[True, (code[1:] != code[:-1]) | (side[1:] != side[:-1]) | (t[1:] != t[:-1])
                       | (combo[1:] != combo[:-1])]
    else:
        change = np.zeros(0, bool)
    starts = np.flatnonzero(change)
    ends = np.r_[starts[1:], n]
    g_t, g_inst, g_side, g_combo = t[starts], code[starts], side[starts], combo[starts]
    g_total = np.add.reduceat(amt, starts) if n else np.zeros(0)
    g_oid = np.minimum.reduceat(tint, starts) if n else np.zeros(0, np.int64)
    order = np.lexsort((g_oid, g_t))
    sizes = (ends - starts)[order]
    offsets = np.r_[0, np.cumsum(sizes)].astype(np.int64)
    idx = (np.concatenate([np.arange(starts[g], ends[g]) for g in order]) if n else np.zeros(0, np.int64))
    return Orders(
        t_ms=g_t[order], oid=g_oid[order], inst=g_inst[order], side=g_side[order], total=g_total[order],
        combo=g_combo[order].astype(bool), offsets=offsets, px=px[idx], amt=amt[idx], tid=tids[idx], names=names,
        expiry=np.array([int(p.expiry.value // 1_000_000) for p in parsed], dtype=np.int64),
        strike=np.array([p.strike for p in parsed], dtype=float),
        kind=np.array([p.kind for p in parsed], dtype="U1"),
    )


def load_trades(currency: str, start, end) -> pd.DataFrame:
    """Lock check first, then the store; block rows and the ``iv`` column are dropped."""
    lock.check(start, end)
    df = store.load_trades(currency, start, end)
    df = _non_block(df)
    return df.drop(columns=["iv"], errors="ignore").reset_index(drop=True)


def last_print(trades: pd.DataFrame) -> dict[str, int]:
    """Last non-block print time (ms) per instrument."""
    df = _non_block(trades)
    return {k: int(v) for k, v in df.groupby("instrument_name")["timestamp"].max().items()}


def print_times(trades: pd.DataFrame) -> dict[str, np.ndarray]:
    """Sorted non-block print times (ms) per instrument."""
    df = _non_block(trades)
    return {k: np.sort(v.to_numpy(np.int64)) for k, v in df.groupby("instrument_name")["timestamp"]}


def listed(orders: Orders, print_t: dict[str, np.ndarray], prior: dict[str, int], L_ms: int,
           lookback_ms: int = LOOKBACK_MS) -> np.ndarray:
    """True where the order's instrument printed in [t-L-lookback, t-L]; ``prior`` seeds the last print before ``print_t``."""
    out = np.zeros(len(orders.t_ms), bool)
    hi = orders.t_ms - L_ms
    lo = hi - lookback_ms
    for i, name in enumerate(orders.names):
        m = orders.inst == i
        if not m.any():
            continue
        arr = print_t.get(name, np.zeros(0, np.int64))
        ok = np.searchsorted(arr, lo[m], side="left") < np.searchsorted(arr, hi[m], side="right")
        if name in prior:
            ok |= (prior[name] >= lo[m]) & (prior[name] <= hi[m])
        out[m] = ok
    return out
