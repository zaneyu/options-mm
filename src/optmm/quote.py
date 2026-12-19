"""Vol-space quoting rule: inventory skew, tick rounding and limit checks.

Pure functions of data known at t - L. Nothing here reads ``iv`` or any later data.
"""

import math
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from volsurface import black76

from optmm.config import T_lt_2d, bucket

__all__ = ["QuoteCfg", "Quote", "bucket", "T_lt_2d", "round_bid", "round_ask", "make_quote", "unit_greeks",
           "side_allowed"]

UNIT = 1e-4  # integer price unit: the finest tick
GUARD = 1e-9
VP = 0.01  # one vol point


@dataclass(frozen=True)
class QuoteCfg:
    """``h`` and ``kappa`` in vol points; ``Q`` quote size per side (coin); ``V_ref`` vega limit per bucket (USD per
    vol point); ``G_ref`` the Gamma$ limit; ``pos_lim`` the absolute per-instrument position limit (coin, 10Q)."""

    h: float
    kappa: float
    Q: float
    V_ref: tuple[float, float, float]
    G_ref: float
    pos_lim: float


class Quote(NamedTuple):
    """Prices in coin, IVs in absolute vol, ``skew`` in vol points. A withdrawn side is NaN."""

    bid: float
    ask: float
    bid_iv: float
    ask_iv: float
    skew: float


def _tick_units(p: float, steps, inclusive: bool = False) -> int:
    """Tick (in 1e-4 units) for price ``p``: the last step whose ``above_price`` is below ``p`` (``<=`` if inclusive)."""
    tick = steps[0][1]
    for above, t in steps:
        if (p >= above - GUARD * UNIT) if inclusive else (p > above + GUARD * UNIT):
            tick = t
    return max(1, round(tick / UNIT))


def round_bid(p: float, steps) -> float:
    """Round down to the tick grid (integer 1e-4 units, 1e-9 guard against float noise)."""
    t = _tick_units(p, steps)
    return math.floor(p / UNIT / t + GUARD) * t * UNIT


def round_ask(p: float, steps) -> float:
    """Round up to the tick grid (integer 1e-4 units, 1e-9 guard against float noise)."""
    t = _tick_units(p, steps)
    return math.ceil(p / UNIT / t - GUARD) * t * UNIT


def make_quote(F, K, T, kind, sigma, V_b, cfg: QuoteCfg, steps) -> Quote:
    """Bid IV = sigma - h - s, ask IV = sigma + h - s, with s = clip(kappa * V_b / V_ref[b], -h, h) (vol points).

    The bid is withdrawn if its IV or rounded price is <= 0. After rounding ask >= bid + tick(bid).
    """
    b = bucket(T)
    if b < 0 or not (np.isfinite(sigma) and sigma > 0):
        return Quote(math.nan, math.nan, math.nan, math.nan, math.nan)
    s = float(np.clip(cfg.kappa * V_b / cfg.V_ref[b], -cfg.h, cfg.h))
    bid_iv = sigma - (cfg.h + s) * VP
    ask_iv = sigma + (cfg.h - s) * VP
    bid = ask = math.nan
    if bid_iv > 0:
        bid = round_bid(float(black76.price_coin(F, K, T, bid_iv, kind)), steps)
        if not bid > 0:
            bid = math.nan
    if ask_iv > 0:
        ask = max(round_ask(float(black76.price_coin(F, K, T, ask_iv, kind)), steps), UNIT)
        if bid == bid:
            ask = max(ask, round(bid / UNIT + _tick_units(bid, steps, inclusive=True)) * UNIT)
    return Quote(bid, ask, bid_iv if bid == bid else math.nan, ask_iv if ask == ask else math.nan, s)


def unit_greeks(F, K, T, sigma, kind, S) -> tuple[float, float]:
    """(vega in USD per vol point, Gamma$) for one coin of the option; Gamma$ = gamma * F * S * 0.01."""
    g = black76.greeks_usd(F, K, T, sigma, kind)
    return float(g["vega"]) * VP, float(g["gamma"]) * F * S * 0.01


def _breach(before: float, after: float, limit: float) -> bool:
    """A fill breaches when it ends past the limit and moves further from zero; reducing a breach is allowed."""
    return abs(after) > limit and abs(after) > abs(before)


def side_allowed(our_side, size, vega1, gamma1, V_b, G, pos, cfg: QuoteCfg, b) -> bool:
    """False if a full-size fill on ``our_side`` (+1 we buy, -1 we sell) would push the bucket vega, the total
    Gamma$ or the instrument position past its limit. ``vega1``/``gamma1`` are per coin from ``unit_greeks``."""
    d = our_side * size
    return not (
        _breach(V_b, V_b + d * vega1, cfg.V_ref[b])
        or _breach(G, G + d * gamma1, cfg.G_ref)
        or _breach(pos, pos + d, cfg.pos_lim)
    )
