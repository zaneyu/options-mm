"""Fill engine: the trade-through rule, crossed quotes and depletion.

A real taker order (side ``taker_side``, prints ``px``/``amt`` best-first for the taker) is checked against the
phantom quote resting at its time. ``our_side`` is +1 when we buy (our bid fills) and -1 when we sell (our ask).
The phantom never changes the flow, and one taker order fills at most one side once.
"""

import math
from dataclasses import dataclass

import numpy as np
from volsurface import costs

from optmm.config import option_maker_fee_coin
from optmm.quote import Quote

__all__ = ["Fill", "Depletion", "maker_qty", "crossed_slices", "match", "CROSSED_MODES", "QTY_EPS"]

EPS = 1e-13  # price tolerance (1e-9 of the 1e-4 price unit): prints and our prices share the tick grid
QTY_EPS = 1e-9  # size tolerance (coin): smaller sizes are float residue and never fill
CROSSED_MODES = ("trade", "withdraw")


@dataclass
class Fill:
    """One fill. ``kind`` is "maker" (at our price, maker fee) or "crossed" (we take through-prints at their VWAP,
    taker fee per slice). ``tids`` are all the taker order's trade ids, for the leave-out refit."""

    t_ms: int
    oid: int
    inst: int
    our_side: int
    qty: float
    price: float
    kind: str
    fee_coin: float
    tids: tuple


def maker_qty(taker_side, px, amt, our_px, resting, q) -> float:
    """Size our resting quote at ``our_px`` makes against the order.

    Taker buy vs our ask ``a``: 0 if ``a > max(px)``, else
    ``min(resting, max(0, sum(amt) - sum_{p<a} amt - (1-q) * sum_{p=a} amt))``. A taker sell is mirrored against our
    bid. A withdrawn side (NaN price) or nothing resting gives 0.
    """
    if not (math.isfinite(our_px) and resting > 0):
        return 0.0
    # signed so that "better for the taker" is always "smaller": taker buy as is, taker sell negated
    p = taker_side * np.asarray(px, float)
    a = taker_side * our_px
    amt = np.asarray(amt, float)
    if a > p.max() + EPS:
        return 0.0
    # sum(amt) - better - (1-q)*equal, written as beyond + q*equal so it does not cancel to float residue
    beyond = amt[p > a + EPS].sum()
    equal = amt[np.abs(p - a) <= EPS].sum()
    return float(min(resting, beyond + q * equal))


def crossed_slices(taker_side, px, amt, our_opp_px, resting) -> list[tuple[float, float]]:
    """``(qty, price)`` slices we take as a taker when the order prints through our opposite side.

    A taker buy prints through our bid at ``p < bid``, a taker sell through our ask at ``p > ask``. Through-prints are
    taken best first (cheapest for a taker buy, dearest for a taker sell) until ``resting`` is used up.
    """
    if not (math.isfinite(our_opp_px) and resting > 0):
        return []
    p = taker_side * np.asarray(px, float)
    amt = np.asarray(amt, float)
    b = taker_side * our_opp_px
    out, left = [], float(resting)
    for j in np.argsort(p, kind="stable"):
        if not p[j] < b - EPS or left <= QTY_EPS:
            break
        take = min(left, float(amt[j]))
        if take > QTY_EPS:
            out.append((take, float(taker_side * p[j])))
            left -= take
    return out


def match(t_ms, oid, inst, taker_side, px, amt, tids, quote: Quote, rest_bid, rest_ask, q, crossed, date):
    """The one fill (or None) a taker order gives against the quote in force.

    ``crossed="trade"``: if the order prints through our opposite side, that side takes the through-prints (best
    first, up to its resting size) at their VWAP with the taker fee per slice, and the other side does not fill.
    ``crossed="withdraw"``: the crossed side is withdrawn and the side the taker reaches fills as maker.
    """
    if crossed not in CROSSED_MODES:
        raise ValueError(f"crossed must be one of {CROSSED_MODES}, got {crossed!r}")
    tids = tuple(tids)
    # our side opposite the taker's direction is our bid for a taker buy, our ask for a taker sell
    opp_px, opp_rest = (quote.bid, rest_bid) if taker_side > 0 else (quote.ask, rest_ask)
    if crossed == "trade":
        sl = crossed_slices(taker_side, px, amt, opp_px, opp_rest)
        qty = sum(s for s, _ in sl)
        if qty >= QTY_EPS:
            price = sl[0][1] if len(sl) == 1 else sum(s * p for s, p in sl) / qty
            fee = sum(costs.option_fee_coin(s, p, date) for s, p in sl)
            return Fill(t_ms, oid, inst, taker_side, qty, price, "crossed", fee, tids)
    our_px, rest = (quote.ask, rest_ask) if taker_side > 0 else (quote.bid, rest_bid)
    qty = maker_qty(taker_side, px, amt, our_px, rest, q)
    if qty < QTY_EPS:
        return None
    return Fill(t_ms, oid, inst, -taker_side, qty, our_px, "maker", option_maker_fee_coin(qty, our_px, date), tids)


class Depletion:
    """Resting size per (instrument, our side) between fills.

    A fill starts or extends a depletion episode: the side rests at ``Q - cumulative fills`` until the LAST fill's
    ``t_ms + L_ms``, when it returns to full size. A fill at or after that time starts a new episode.
    """

    def __init__(self):
        self._ep: dict[tuple[int, int], tuple[int, float]] = {}  # (inst, side) -> (refill_ms, cum_qty)

    def remaining(self, inst, side, t_ms, Q) -> float:
        ep = self._ep.get((inst, side))
        if ep is None or t_ms >= ep[0]:
            return float(Q)
        r = float(Q) - ep[1]
        return r if r >= QTY_EPS else 0.0

    def record(self, inst, side, qty, t_ms, L_ms) -> None:
        key = (inst, side)
        ep = self._ep.get(key)
        cum = ep[1] if ep is not None and t_ms < ep[0] else 0.0
        self._ep[key] = (t_ms + L_ms, cum + float(qty))
