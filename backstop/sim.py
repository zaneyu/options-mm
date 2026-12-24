"""Rest one bid and one offer a fixed distance from the mark in every listed option, hedge the delta, hold to expiry."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numba import njit

from backstop.marks import STEP

DAY = 86_400_000


@dataclass(frozen=True)
class Rules:
    width_bp: float = 60.0  # distance from fair, in basis points of the index (option prices are fractions of it)
    clip: float = 5.0  # BTC of options taken per instrument and side in any minute
    limit: float = 10.0  # BTC of options held per instrument, either way
    band: float = 0.25  # BTC of net delta left unhedged between half-hourly checks
    option_fee: float = 3e-4  # maker fee, fraction of index
    fee_cap: float = 0.125  # of the option price
    perp_cost: float = 6e-4  # taker fee 5 bp plus 1 bp of slippage
    delivery_fee: float = 1.5e-4
    total: float = np.inf  # BTC of options held in all, long plus short; added after the test run, off by default
    min_days: float = 0.04  # stop quoting an hour before expiry


def tick(price, up):
    """Round to Deribit's grid (0.0001 up to 0.005, then 0.0005), away from fair."""
    size = np.where(price > 0.005, 0.0005, 0.0001)
    return np.where(up, np.ceil(price / size - 1e-9), np.floor(price / size + 1e-9)) * size


def candidates(o: pd.DataFrame, rules: Rules, fair=None) -> pd.DataFrame:
    """Prints that went strictly through our quote. An equal price is not a fill, so no queue is assumed."""
    fair = o["fair"] if fair is None else fair
    side = o["side"].to_numpy()
    quote = tick((fair + side * rules.width_bp / 1e4).to_numpy(), side > 0)
    hit = ((side * (o["price"].to_numpy() - quote) > 1e-9) & (quote > 0) & (o["T"].to_numpy() * 365 > rules.min_days)
           & o["vol"].notna().to_numpy() & (o["row"].to_numpy() >= 0))
    k = o[hit].copy()
    k["quote"] = quote[hit]
    return k


@njit
def _run(ft, frow, fside, fq, fmark, fS, famt, fdelta, grid, S, rate, V, D, exp_g, settle, daily_expiry,
         clip, limit, band, ofee, cap, pcost, dfee, total):
    ng, n = len(grid), V.shape[0]
    pos, taken, since = np.zeros(n), np.zeros((n, 2)), np.full((n, 2), -10**15, np.int64)
    size = np.zeros(len(ft))
    part = np.zeros((ng, 6))  # edge at the mark, option fees, option moves, hedge moves, hedge costs, funding
    risk = np.zeros((ng, 3))  # net delta before hedging, gross BTC held, instruments held
    hedge = held = 0.0
    live = np.zeros(n, np.bool_)
    i = 0
    for g in range(ng - 1):
        # hedge at the grid time
        net = gross = 0.0
        cnt = 0
        for r in np.flatnonzero(live):
            net += pos[r] * D[r, g]
            gross += abs(pos[r])
            cnt += 1
        risk[g, 0], risk[g, 1], risk[g, 2] = net + hedge, gross, cnt
        if abs(net + hedge) > band:
            part[g, 4] -= pcost * abs(net + hedge) * S[g]
            hedge = -net
        part[g, 3] += hedge * (S[g + 1] - S[g])
        part[g, 5] -= hedge * S[g] * rate[g]
        for r in np.flatnonzero(live):
            part[g, 2] += pos[r] * (V[r, g + 1] - V[r, g])
        while i < len(ft) and ft[i] < grid[g + 1]:
            r, s = frow[i], fside[i]
            if ft[i] >= grid[g] and not np.isnan(V[r, g + 1]):
                d = 0 if s > 0 else 1
                if ft[i] - since[r, d] >= 60_000:
                    since[r, d], taken[r, d] = ft[i], 0.0
                x = min(famt[i], clip - taken[r, d], limit + s * pos[r])
                if -s * pos[r] >= 0:  # adds to the position
                    x = min(x, total - held)
                if x > 1e-9:
                    taken[r, d] += x
                    size[i] = x
                    held -= abs(pos[r])
                    pos[r] -= s * x
                    held += abs(pos[r])
                    live[r] = True
                    part[g, 0] += s * x * (fq[i] - fmark[i]) * fS[i]
                    part[g, 1] -= x * fS[i] * min(ofee, cap * fq[i])
                    part[g, 2] -= s * x * (V[r, g + 1] - fmark[i] * fS[i])
                    h = s * x * fdelta[i]  # hedged at once
                    hedge += h
                    part[g, 3] += h * (S[g + 1] - fS[i])
                    part[g, 4] -= pcost * abs(h) * fS[i]
            i += 1
        for r in np.flatnonzero(live):
            if exp_g[r] == g + 1:
                if not daily_expiry[r]:
                    part[g, 1] -= abs(pos[r]) * min(dfee * settle[r], cap * V[r, g + 1])
                held -= abs(pos[r])
                pos[r], live[r] = 0.0, False
            elif pos[r] == 0:
                live[r] = False
    return size, part, risk


PARTS = ["edge", "option_fees", "option_moves", "hedge_moves", "hedge_costs", "funding"]


def simulate(o, book, rules: Rules, funding: pd.DataFrame, fair=None):
    """Daily P&L by part, risk on the grid and the fills. Marks come from ``marks.value_grid``."""
    grid, S, inst, V, D = book
    k = candidates(o, rules, fair)
    j = np.searchsorted(funding["t"].to_numpy(), grid, side="right")
    rate = np.where(j < len(funding), funding["rate"].to_numpy()[np.minimum(j, len(funding) - 1)], 0.0) * STEP / 3.6e6
    exp_g = ((inst["texp"].to_numpy() - grid[0]) // STEP).astype(np.int64)
    week = pd.to_datetime(inst["texp"], unit="ms").dt.day_of_week.to_numpy()
    size, part, risk = _run(
        k["t"].to_numpy(), k["row"].to_numpy(), k["side"].to_numpy(), k["quote"].to_numpy(), k["mark"].to_numpy(),
        k["S"].to_numpy(), k["amount"].to_numpy(), k["delta"].to_numpy(), grid, S, rate, V, D, exp_g,
        inst["settle"].to_numpy(), week != 4, rules.clip, rules.limit, rules.band, rules.option_fee, rules.fee_cap,
        rules.perp_cost, rules.delivery_fee, rules.total)
    k["size"] = size
    day = pd.to_datetime(grid // DAY * DAY, unit="ms")
    daily = pd.DataFrame(part, columns=PARTS).groupby(day).sum()
    daily["net"] = daily.sum(axis=1)
    return daily, pd.DataFrame(risk, columns=["net_delta", "gross", "instruments"], index=pd.to_datetime(grid, unit="ms")), \
        k[k["size"] > 0]


def day_after(fills: pd.DataFrame, book, rules: Rules, steps: int = 48) -> pd.Series:
    """USD per fill: edge at the mark less the option fee and the opening hedge, plus the hedged move of the mark until
    the first grid time and then ``steps`` more, or expiry. Exit costs are not charged: the position is still held."""
    grid, S, inst, V, D = book
    x = np.zeros(len(fills))
    settle, texp = inst["settle"].to_numpy(), inst["texp"].to_numpy()
    for i, f in enumerate(fills.itertuples()):
        g, last = int((f.t - grid[0]) // STEP) + 1, int((texp[f.row] - grid[0]) // STEP)
        end = min(g + steps, last)
        if end >= len(grid):
            x[i] = np.nan
            continue
        v, d = V[f.row, g:end + 1], D[f.row, g:end + 1]
        s = S[g:end + 1].copy()
        if end == last:
            s[-1] = settle[f.row]
        gain = v[0] - f.mark * f.S - f.delta * (s[0] - f.S) + (np.diff(v) - d[:-1] * np.diff(s)).sum()
        cost = f.S * (min(rules.option_fee, rules.fee_cap * f.quote) + rules.perp_cost * abs(f.delta))
        x[i] = f.size * (f.side * (f.quote - f.mark) * f.S - cost - f.side * gain)
    return pd.Series(x, index=fills.index)


def weekly_interval(daily: pd.Series, reps: int = 10_000, seed: int = 20261224):
    """Mean per day and its 95% percentile interval from resampling runs of seven days."""
    v = daily.to_numpy()
    w = v[:len(v) // 7 * 7].reshape(-1, 7).mean(1)
    m = np.random.default_rng(seed).choice(w, (reps, len(w))).mean(1)
    return float(v.mean()), [float(q) for q in np.percentile(m, [2.5, 97.5])]
