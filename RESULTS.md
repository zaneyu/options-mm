# Results

BTC options market-making replay, holdout 2025-12-01 to 2026-11-30 (365 days). USD per day unless stated. The
protocol, the frozen configuration and every decision rule are in [PREREGISTRATION.md](PREREGISTRATION.md); the
design is in [the spec](docs/superpowers/specs/2026-12-19-options-mm-design.md). Numbers below are copied from
`results/holdout/BTC/` (`endpoints.json`, `decomposition.csv`, `sensitivity.csv`, `counts.json`, `by_bucket.csv`,
`markouts.csv`) and `results/forward/BTC/`.

## Verdict

**The strategy as specified loses money out of sample.** The chosen configuration (`BTC_mark_h4_k1_b2_L1_q0.5_ct_c0`:
fair value from the instrument's own mark, half-spread 4 vol points, inventory skew kappa = 1, hedge band 2 BTC,
1 s latency, queue share 0.5) lost a mean of **-3,863 per day** over the holdout (total -1.41M), HAC t = -5.10.

The pre-registered Q1 verdict label is **"underpowered"**. The rule is: "edge exists" if the one-sided 95% HAC lower
bound is above 0; otherwise "no evidence" if the minimum detectable effect (MDE) is at most delta, else
"underpowered". The design MDE (2,550) is above delta (652), so this test would usually fail to certify an edge of
size delta: with the one-sided normal approximation that `infer.mde` uses (se = MDE / (1.645 + 0.842) = 1,025), power at
delta is Phi(652 / 1,025 - 1.645), about 16%, and "no evidence" was unreachable. That label says nothing about the sign here. The estimate is
decisively negative: the two-sided 95% CI on the mean is [-5,347, -2,379] (`sensitivity.csv`, chosen row), and
the HAC t is -5.10. This is not a close call that more data might flip. It repeats the design year, where all 54 grid
configurations lost money and the chosen one lost -3,463 per day (HAC t -3.38; rolling-origin estimate -3,163).

Reference edge is positive and large as measured against the model's `ssvi` reference, and the accounts then lose it
(decomposition below). That is not evidence that a spread was earned and then lost to inventory. Day by day, `edge_ref`
and the vega term move against each other:

| correlation of daily `edge_ref` and vega | holdout, raw | holdout, fill count held fixed | design, raw | design, fill count held fixed |
|---|---:|---:|---:|---:|
| chosen run (mark) | -0.72 | -0.47 | -0.49 | -0.18 |
| ssvi run | -0.91 | -0.60 | -0.73 | -0.42 |

"Fill count held fixed" is the partial correlation given the day's number of fills. In the chosen holdout run the same
partial correlations for delta, gamma, theta, vanna and volga are within ±0.19 (the raw ones are larger, from -0.38 to
+0.34). The booked edge and the vega loss look like the same reference-fit error, booked at the fill and then reversed.
The correlation is measured; the cause is not established. The design year is a weaker case: with fill count held fixed,
volga (-0.71) and the residual (+0.82) move with `edge_ref` far more than vega does in the chosen run. (Computed from
`frozen_daily.parquet` and `grid_daily.parquet`; the ssvi holdout run uses 363 days, see Q2.)

**Do not read it as spread captured.** On 24 days with real
quotes, twelve of them in this holdout, the reference credits the saved fills with +31.1 USD each and the order book
just before each fill gives -3.4 [-9.0, +2.0]. The pre-registered reading is unresolved: no evidence of a positive
average edge against the market
([historical quote check](#historical-quote-check-is-the-design-and-holdout-edge-real)).

## Q1: does net P&L have positive mean? (the headline)

| | value |
|---|---:|
| days | 365 |
| mean net P&L | -3,863 |
| SD of daily P&L | 14,279 |
| HAC t (5 lags) | -5.10 |
| one-sided 95% lower bound (decides) | -5,109 |
| size-corrected lower bound (critical value 1.878, secondary) | -5,285 |
| two-sided 95% CI | [-5,347, -2,379] |
| delta (10% of design mean abs daily edge_ref) | 652 |
| design MDE, 80% power | 2,550 |
| pre-registered verdict | **underpowered** |

- Positive days: 108 of 365; median day -2,499 (daily statistics from `frozen_daily.parquet`). Worst day 2026-02-06 (-198,656); the two worst days together
  are -273,646 of the -1.41M total.
- The terminal book (2026-11-30) is valued at the `ssvi` reference, as pre-registered. Liquidating it across
  h = 4 vol points instead (a labelled sensitivity, not the headline) gives -3,900 per day, lower bound -5,146.
- Selection caveat (from the pre-registration): the chosen configuration is the least bad of 54 losers on design, so
  the design t is not evidence of anything. The holdout number is out of sample for the configuration choice.

### Decomposition of the Q1 total

`decomposition.csv`, chosen row. The identity (`attrib.py`) is
`pnl = edge_ref + delta + gamma + theta + vega + vanna + volga + carry + residual + hedge + settlement + basis
- fee_option - fee_hedge - slip_hedge - fee_delivery`, with the costs stored as positive numbers. `edge_ref` is
`our_side * qty * (fair_ssvi - price) * S` at the fill: positive when we buy below or sell above the `ssvi`
reference. The Greek terms are the held book's change in `ssvi` value, stepped at every event (fill, hedge, hourly mark); `hedge` is
(coin balance + perp coin) x (S1 - S0): the perp hedge plus the revaluation of the coin balance, where premiums and
fees accumulate. Funding (-28,735) is reported and not netted, so it is not in the total.

| term | total over 365 days |
|---|---:|
| edge_ref | +1,776,458 |
| delta (options) | +883,575 |
| hedge (perp + coin balance) | -2,187,194 |
| gamma | +928,789 |
| theta | -1,071,235 |
| vega | -1,269,142 |
| vanna | -30,369 |
| volga | +456,076 |
| carry | +9,897 |
| residual | -15,964 |
| settlement | -25,915 |
| hedge basis | -38,838 |
| option fees | -323,702 |
| hedge fees | -479,439 |
| hedge slippage | -6,866 |
| delivery fees | -16,124 |
| **total** | **-1,409,993** |

(The identity residual is -1.9e-7.) What eats the spread:

- **Fees take 0.83M of the 1.78M edge**: option fees 0.32M (so what the tables call "spread capture before inventory" is +1.45M),
  hedge fees 0.48M, slippage and delivery fees 0.02M.
- **Delta and hedge are one item.** The options' delta term (+0.88M) and the hedge term (perp plus coin-balance revaluation, -2.19M) net to
  **-1.30M**: the hedged delta exposure lost money on net; the coin balance, where premiums and fees accumulate, is
  part of the hedge term. I have not decomposed this further (hedge timing and
  band, against the underlying moves in the figure's two jump episodes).
- **Vega -1.27M, volga +0.46M**: the book carried vega that moved against it, partly offset by convexity in vol.
  The 00:00 snapshot is the overnight position, so end-of-day vega is the exposure carried overnight: the three
  buckets sum to +856 USD per vol point on average (long on 82% of days, 10th to 90th percentile -368 to +2,402),
  with single-bucket peaks of 2.3k to 3.0k. At a vega term of -3.5k per day, a long book of that size could account
  for a good part of it through overnight vol moves alone; I have not split the term into overnight and intraday.
- **Theta -1.07M against gamma +0.93M**: net -0.14M, small. The book was net **long gamma** on this
  holdout (gamma = q x 1/2 Gamma x dF^2, theta = q x Theta x dt, so a positive gamma term with a negative theta term
  is a long-gamma book), the opposite of the design year (gamma -1.01M, theta +0.41M; PREREGISTRATION.md section 0).
  The pre-registered label "short-gamma carry" is therefore a name for the sum, not the sign of the book.
- Together: reference edge less option fees +1.45M; hedge costs and delivery fees -0.50M; delta plus hedge -1.30M; vega plus
  volga plus vanna -0.84M; theta plus gamma -0.14M; the rest (carry, residual, settlement, basis) -0.07M (-70,820). The
  rounded pieces sum to -1.40M; unrounded they sum to -1,409,993.

**The caveat that applies to the whole table.** Noise in the hourly reference fit can inflate `edge_ref`; the
offsetting loss then lands in the vol terms and the hedge, not in the edge (PREREGISTRATION.md section 0). The
decomposition cannot tell "we captured a real spread and inventory took it back" from "part of the edge was fit
noise". The [historical quote check](#historical-quote-check-is-the-design-and-holdout-edge-real) measures the gap between the
reference and the market at the moments the strategy was filled, on 24 days: it is as large as the whole edge. The markouts below point toward adverse selection in addition (negative markouts at every horizon in the
two shorter buckets), but they are different populations (below).

### Secondary estimates (each with a HAC CI; neither is a claim)

| estimate | mean | 95% CI | HAC t |
|---|---:|---|---:|
| spread capture before inventory (`edge_ref` - option fees) | +3,980 | [2,933, 5,027] | 7.45 |
| plus short-gamma carry, which includes the variance premium | +2,151 | [1,217, 3,086] | 4.51 |

The second is `edge_ref` less option, hedge and slippage costs, plus hedge basis, theta and gamma. Neither covers the
delta/hedge, vega or volga terms, so both are far from the -3,863 total: the -6,000 per day between the second
estimate and the total is the delta/hedge and vega terms net of volga and the small remainder. Positive secondaries
beside a negative total are what the pre-registration said to expect, and are not evidence of a tradeable edge.

## Q2: does the fair-value source matter? (ssvi minus mark)

**ssvi - mark = -6,562 per day, 95% CI [-10,382, -2,742], HAC t -3.37, n = 363.** The CI excludes 0, so this is a
claim: quoting off A's hourly SSVI surface did worse than quoting off the instrument's mark. The mean ssvi run is
about -10,400 per day against -3,863 for mark.

**Two days are missing, and why.** The ssvi run's daily P&L on 2026-04-11 is -inf and on 2026-04-12 is +inf, so
both were dropped (n = 363). Diagnosis (done after the run, read-only; `.superpowers/sdd/2026-12-19-options-mm/
diag-inf-report.md`): the dated future BTC-15APR26 was listed on 2026-04-11 around 09:02 and its 1-minute candles are
zero-filled until its first print at 01:50 on 04-12. A's forward construction (`volsurface` `forward.py`, lines
151-153) takes the last candle close as the future price with no positivity check, so the forward for that expiry
was F = 0 in 15 hourly fits (04-11 10:00 to 04-12 00:00). F = 0 is finite, so it passed every `isfinite` guard; a
short 0.15-BTC put on that expiry then valued at -inf. Two consequences:

1. The valuation glitch: repaired post hoc, the two days together are -17,080 for ssvi against -11,733 for mark. The
   post-hoc Q2 (labelled post-hoc, never replacing the pre-registered number above) moves each CI endpoint by less
   than 45: mean -6,541, CI [-10,341, -2,740] with the two days split, and -6,558 [-10,368, -2,749] with them as one
   observation. The conclusion is unchanged.
2. A real difference remains: with F = 0 the ssvi run's held-book valuation was not finite, so every order went unquoted as "stale" for **15 hours**
   (zero fills from 2026-04-11 10:00 to 04-12 00:59 against 78 for the mark run), so the ssvi run is not fair to mark
   there. The direction of that effect is unknown; given the ssvi run's mean of -10.4k per day it is small next to
   Q2's CI half-width of 3.8k, but it is not removed by the repair.

The ETH sensitivity row is the same cause class (zero dated-future closes in its fits): 6 NaN days (2026-04-17, 04-18, 05-23 to 05-26), n = 359. No BTC
sensitivity row has a non-finite day. **Not fixed:** the fix is described, not applied (single-shot holdout). It is
to keep a dated-future close only if it is positive and finite in A's `forward.py` and B's `_curve_inputs`; treat
F <= 0 as stale in `market.forwards` and the reference marker; assert a finite P&L in `Accountant.close_day`. **A has
since fixed its side** (`vol-surface` `a897ca6`) and audited its own holdout: the same 15 hours were affected, 30-day
implied vol moved by at most 0.02 points in any affected BTC hour, and none of A's decisions changed. B's results still use the pinned,
unfixed version.

## Q3: does inventory skew help? (kappa = 1 against kappa = 0)

**No evidence.** The pair is the chosen run (kappa 1) against the same configuration with kappa 0. "Skew helps"
needed both (i) the bootstrap 95% upper bound of SD(kappa 1)/SD(kappa 0) below 1 and (ii) the one-sided lower bound of
the mean difference above -delta (-652). Result: SD ratio 0.996, upper bound **1.003** (fails (i): needs below 1);
mean difference +72 per day, lower bound +11 (passes (ii)). Q3's MDE (193) is below delta, so "underpowered" was not
reachable and the label is "no evidence". The skew barely acts because the limits rarely bind: limit-withdrawn
quotes are 0.12% of orders (3,971 of 3,210,506), and the skew scales with the book's vega relative to V_ref, which
the book never approaches at the end of the day (figure below).

## Sensitivity rows (none is a claim)

Chosen configuration with one thing changed; HAC 95% CIs; the paired difference is to the chosen row.

| Row | days | fills | mean / day | 95% CI | HAC t | paired difference to chosen (95% CI) |
|---|---:|---:|---:|---|---:|---|
| chosen | 365 | 54,349 | -3,863 | [-5,347, -2,379] | -5.10 |  |
| q0 | 365 | 37,200 | -3,299 | [-4,619, -1,980] | -4.90 | +564 [296, 831] |
| q1 | 365 | 53,718 | -4,072 | [-5,670, -2,473] | -4.99 | -209 [-369, -48] |
| L5 | 365 | 57,968 | -4,175 | [-5,814, -2,537] | -4.99 | -312 [-562, -63] |
| L60 | 365 | 74,265 | -6,100 | [-8,572, -3,628] | -4.84 | -2,237 [-3,389, -1,086] |
| combos | 365 | 55,303 | -3,893 | [-5,425, -2,360] | -4.98 | -30 [-130, 71] |
| crossed_withdraw | 365 | 40,641 | -3,325 | [-4,693, -1,958] | -4.77 | +538 [219, 857] |
| eth | 359 | 45,815 | -2,276 | [-3,118, -1,435] | -5.30 |  |

All eight rows are negative. Observations, not findings: giving ourselves the worst queue position at an equal price
(q = 0) is less bad, not worse, with 32% fewer fills; withdrawing crossed sides instead of trading them is less bad
(+538 per day), consistent with crossed fills being a loss-making part of the fill rule; and 60 s latency adds fills
and loses 2,237 per day more. The ETH row uses ETH sizing and a 10 ETH quote on its own 359 days; it is not paired.

## Shares and counts (chosen run)

Orders (taker orders in the store, after the exclusions): 3,210,506. Quoted: 1,794,008 (55.9%). Fills: 54,349.

| not quoted because | orders | share |
|---|---:|---:|
| expiry under 2 days | 1,030,124 | 32.1% |
| out of scope (moneyness or expiry range) | 338,952 | 10.6% |
| no fair value | 26,339 | 0.82% |
| instrument not listed (`not_listed`) | 17,054 | 0.53% |
| a limit (instrument, vega or gamma) would be breached | 3,971 | 0.12% |
| underlying stale | 58 | 0.002% |

- **Fair source of quoted orders:** mark 76.9% (1,379,437), ssvi fallback 23.1% (414,571). (The design year was 82/18.)
- **Underlying source:** print `index_price` 96.1%, perp-candle fallback 3.9% (70,025 orders).
- **Crossed fills: 14,732 of 54,349 (27.1%)**, priced at the VWAP over the through-prints with the taker fee (a
  departure from the spec, PREREGISTRATION.md 5c). By bucket (<=7 d / 7-30 d / 30-120 d): 10,955 of 40,690, 3,239
  of 12,014, 538 of 1,645.
- **The crossed-fill price is an optimistic assumption.** A crossed fill gets the print's price, which is right only if
  the offer behind the print was resting before our quote. If it arrived later, it would have hit our resting quote at
  our own price, which is worse for us. The effect has not been measured; the `crossed_withdraw` row removes the crossed
  side altogether and so does not measure it. The crossed rows of the historical quote check use the same prices.
- **Fills on expiries not fitted in that hour's snapshot (unfitted):** 12,962 of 54,349 (23.9%); by bucket 11,452 of
  40,690 (28.1%), 1,150 of 12,014 (9.6%), 360 of 1,645 (21.9%). Their `ssvi` IV is A's `theta_at` interpolation or
  extrapolation.
- Reference fits: 4 hours had no fit; the reference mark used a fit from an earlier hour, or no fit, in 249 of 8,760 hours (2.8%) (`stale_ref_hours`; the
  45,000 `held_sigma` marks are a separate counter);
  the underlying was never stale.
- Maker fills 39,617; hedge trades 5,160.

## Descriptive tables

Per fill (USD), chosen run. `edge_ref / fill` is the mean over all fills in the row. Markouts are on the book's
position, signed so that negative means the position lost value: 1, 5 and 60 m are **delta** markouts over all
fills (`mo_d1`, `mo_d5`, `mo_d60`). Theta H1 and vol H1/H2 are the **theta (at constant sigma)** and **vol** markouts at
the first and second hourly fit after the fill (H1, H2), and are **per-fill means over the 5% leave-out sample
only** (last column gives its size), because that is the only population on which a fit that excludes the fill's own
prints was built. The two groups are different populations and different quantities; they are not additive and
not comparable to `edge_ref / fill` as shares. Sample sizes in the H1/H2 columns are small in the thin rows.

**By expiry bucket**

| Expiry bucket (days) | fills | edge_ref / fill | 1 m | 5 m | 60 m | theta H1 | vol H1 | vol H2 | n (H1/H2 sample) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| (0,7] | 40,690 | 30.7 | -2.65 | -3.73 | -16.23 | -0.19 | -14.4 | -15.5 | 2,130 / 2,121 |
| (7,30] | 12,014 | 32.3 | -3.28 | -2.84 | -6.31 | -0.08 | -16.4 | -17.7 | 618 / 620 |
| (30,120] | 1,645 | 84.2 | -1.68 | 0.87 | 12.22 | -0.03 | -25.4 | -29.7 | 78 / 78 |

**By moneyness**

| Moneyness k = ln(K/F) | fills | edge_ref / fill | 1 m | 5 m | 60 m | theta H1 | vol H1 | vol H2 | n (H1/H2 sample) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| (-0.35,-0.15] | 5,589 | 13.2 | -2.07 | -2.25 | -3.63 | 0.06 | -3.4 | -3.7 | 285 / 284 |
| (-0.15,-0.05] | 8,566 | 20.9 | -2.94 | -4.23 | -11.54 | -0.07 | -12.7 | -14.1 | 508 / 506 |
| (-0.05,0.05] | 20,553 | 55.8 | -3.17 | -3.81 | -26.33 | -0.36 | -27.4 | -28.0 | 1,052 / 1,046 |
| (0.05,0.15] | 10,085 | 22.4 | -2.33 | -2.76 | -5.46 | -0.10 | -9.3 | -13.3 | 506 / 508 |
| (0.15,0.35] | 9,556 | 15.8 | -2.59 | -3.08 | -0.08 | -0.03 | -3.8 | -3.9 | 475 / 475 |

**By taker-size decile** (decile 1 smallest)

| Taker-size decile | fills | edge_ref / fill | 1 m | 5 m | 60 m | theta H1 | vol H1 | vol H2 | n (H1/H2 sample) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5,435 | 9.8 | -1.00 | -0.55 | -3.33 | -0.02 | -5.9 | -5.6 | 288 / 288 |
| 2 | 5,435 | 6.4 | -0.72 | -0.69 | -2.87 | -0.07 | -1.7 | -1.6 | 302 / 302 |
| 3 | 5,435 | 6.6 | -0.47 | -0.51 | -2.71 | -0.04 | -3.0 | -2.8 | 298 / 298 |
| 4 | 5,435 | 6.3 | -0.38 | -0.42 | -2.74 | -0.02 | -4.2 | -4.6 | 298 / 301 |
| 5 | 5,435 | 15.1 | -1.26 | -1.22 | -7.07 | -0.13 | -5.9 | -7.4 | 273 / 270 |
| 6 | 5,435 | 26.8 | -0.82 | -0.63 | -7.59 | -0.24 | -13.6 | -12.4 | 280 / 280 |
| 7 | 5,435 | 47.7 | -3.16 | -3.67 | -22.23 | -0.52 | -14.5 | -18.0 | 298 / 298 |
| 8 | 5,435 | 72.2 | -6.84 | -9.60 | -28.12 | -0.33 | -40.6 | -38.1 | 267 / 262 |
| 9 | 5,435 | 72.3 | -7.62 | -10.23 | -36.01 | -0.22 | -30.3 | -38.5 | 260 / 259 |
| 10 | 5,434 | 63.6 | -5.35 | -6.41 | -19.10 | -0.02 | -37.9 | -42.0 | 262 / 261 |

**By UTC hour of the fill**

| UTC hour | fills | edge_ref / fill | 1 m | 5 m | 60 m | theta H1 | vol H1 | vol H2 | n (H1/H2 sample) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 2,583 | 46.9 | -3.59 | -4.23 | -0.69 | -0.16 | -10.4 | -10.7 | 139 / 136 |
| 1 | 2,737 | 33.5 | -3.23 | -4.24 | -18.88 | -0.07 | -22.0 | -28.6 | 136 / 135 |
| 2 | 2,663 | 27.0 | -2.48 | -1.08 | -9.42 | -0.37 | -11.0 | -20.4 | 144 / 142 |
| 3 | 2,162 | 32.2 | -4.08 | -3.26 | -16.26 | -0.47 | -18.4 | -23.9 | 117 / 117 |
| 4 | 1,787 | 34.6 | -1.79 | -3.39 | 2.74 | -0.31 | -17.1 | -20.6 | 84 / 86 |
| 5 | 1,890 | 28.5 | -0.34 | -1.00 | -1.61 | -0.35 | -11.5 | -12.6 | 93 / 93 |
| 6 | 2,314 | 30.9 | -2.32 | -5.28 | -24.34 | -0.12 | -25.2 | -40.6 | 132 / 131 |
| 7 | 3,055 | 34.0 | -1.77 | -2.23 | -14.10 | -0.30 | -29.3 | -28.6 | 122 / 125 |
| 8 | 2,902 | 24.6 | -1.92 | -3.80 | -14.99 | -0.18 | -6.0 | -7.1 | 156 / 155 |
| 9 | 1,839 | 27.2 | -5.30 | -9.74 | -19.54 | -0.08 | -1.4 | -8.3 | 103 / 103 |
| 10 | 1,399 | 24.4 | -1.90 | -1.40 | -1.73 | -0.02 | -11.3 | -9.8 | 88 / 87 |
| 11 | 1,749 | 24.3 | -1.19 | -2.39 | -16.90 | -0.42 | -8.4 | -4.7 | 97 / 97 |
| 12 | 1,918 | 20.8 | -3.52 | -2.79 | -4.84 | 0.09 | -7.0 | -7.3 | 111 / 111 |
| 13 | 2,246 | 28.0 | -3.21 | -4.33 | -9.68 | -0.19 | -7.0 | -9.4 | 95 / 95 |
| 14 | 2,905 | 29.7 | -4.52 | -2.61 | -11.04 | -0.14 | -9.5 | -7.2 | 171 / 171 |
| 15 | 3,498 | 37.7 | -4.57 | -3.83 | -28.04 | 0.02 | -28.6 | -28.9 | 180 / 180 |
| 16 | 2,798 | 44.4 | -1.05 | -3.57 | -30.18 | -0.06 | -11.2 | -11.3 | 144 / 144 |
| 17 | 2,098 | 30.2 | -0.43 | -1.38 | -3.55 | -0.06 | -11.3 | -5.6 | 115 / 113 |
| 18 | 2,037 | 30.7 | -3.07 | -4.80 | -7.97 | 0.05 | -16.4 | -21.2 | 99 / 98 |
| 19 | 1,972 | 37.1 | -3.50 | -3.86 | -12.07 | -0.16 | -6.3 | -3.1 | 107 / 106 |
| 20 | 1,992 | 36.7 | -2.07 | -0.81 | -14.45 | -0.16 | -25.9 | -21.1 | 107 / 107 |
| 21 | 1,846 | 39.0 | -1.67 | -2.11 | -12.19 | -0.34 | -13.0 | -15.7 | 84 / 85 |
| 22 | 2,016 | 36.3 | -4.14 | -5.02 | -9.99 | 0.11 | -25.5 | -24.0 | 99 / 98 |
| 23 | 1,943 | 36.5 | -3.21 | -4.08 | -14.88 | -0.38 | -24.3 | -12.3 | 103 / 104 |

Overall per-fill means: edge_ref +32.7; delta markout -2.76 (1 m), -3.39 (5 m), -13.18 (60 m); theta H1 -0.16;
vol -15.14 (H1), -16.36 (H2). The 60-minute delta markout and the H1 vol markout are each a third to a half the size
of the reference edge per fill, and they are not additive with one another.
The (30,120] row has a positive 60-minute markout (+12.2) on 1,645 fills and a large negative vol markout on 78 sampled
fills; neither supports more than "thin". Reference edge and adverse markouts are both largest at the money and in
the larger taker deciles, where the flow is.

## Figures

All four are made by `scripts/make_figures.py` from `results/holdout/BTC/` only, into
`results/holdout/BTC/figures/`.

![cumulative P&L and its attribution](results/holdout/BTC/figures/cum_pnl_attribution.png)

`cum_pnl_attribution.png`: cumulative daily P&L of the chosen run (black line, ending at -1.41M) over the
identity's terms, positive terms stacked upward, negative downward, costs as one pink band. Reference edge
rises steadily; the hedge and vega bands fall away more than it rises; two episodes (early February 2026 and
mid-to-late August 2026) show large offsetting jumps in the delta and hedge bands.

![markout curve](results/holdout/BTC/figures/markout_curve.png)

`markout_curve.png`: per-fill mean markout by expiry bucket at 1 m, 5 m, 60 m (delta, all fills) and H1, H2 (theta + vol
markouts, 5% sample only). The plotted line joins two populations that are not comparable (all fills at 1/5/60 m,
the 5% sample at H1/H2), so read the two groups separately, not as one curve. The two shorter buckets lose more at 60 m than at 1 m and 5 m; the (30,120] bucket is positive at 60 m
and strongly negative at H1/H2 on 78 sampled fills.

![edge against adverse selection](results/holdout/BTC/figures/edge_vs_adverse.png)

`edge_vs_adverse.png`: per-fill reference edge (blue) against the 60-minute delta markout (orange) by moneyness. Both
peak in the central bucket; the markout is negative in four of the five buckets and about zero in the last.

![end-of-day net vega](results/holdout/BTC/figures/inventory_vega.png)

`inventory_vega.png`: **end-of-day** net vega per expiry bucket through the year against +-V_ref (25,579, 68,019 and
105,924). At the close the largest absolute vega is 9.0%, 4.4% and 2.6% of the limit in the three buckets (end-of-day
gamma 8.6% of G_ref at most). The 00:00 snapshot is the overnight position; intraday excursions are not visible.

## Forward check: a sanity check, not a calibration

`results/forward/BTC/`. The recorder of real order books started on 2026-12-19, so books existed for one day when this check ran:
245 of 288 five-minute snapshots. Trades were replayed for 2026-12-01 to 2026-12-19 (19 days, 11,206 simulated
fills; 183 on the recorded day). It uses the frozen chosen configuration.

| check | value | n |
|---|---:|---:|
| fills whose phantom price beat the best bid/ask recorded just before the fill | 0.821 | 112 fills |
| phantom side inside the recorded best bid/ask (share of probes) | 0.085 (bid 0.079, ask 0.090) | 72,141 |
| fill rate within 5 min while inside | 0.0020 | 6,105 |
| missed flow, upper bound (share inside x (1 - fill rate)) | 0.084 | 72,141 |
| mid IV minus ssvi IV (vol points), all buckets | +2.11 mean, +0.28 median (SD 8.7) | 4,845 |
| mid IV minus ssvi IV, shortest bucket | +4.35 mean, +2.26 median | 2,154 |

What it suggests: 82% of the 112 comparable fills were priced better than the displayed best. An earlier version of
this file concluded that the front-of-queue assumption is not what carries those fills. **That is withdrawn.** It rested
on 112 fills from one day, and "better than the displayed best" also counts a quote at or through the opposite side.
The 24 days of real quotes below put 41% of maker fills at or beyond the opposite best, 19% inside the spread, 39% at
the best price and 1% behind it. A quote improving on the book is also assumed to rest untouched until the print, judged
against snapshots up to 5 minutes old (plus the fetch lag below). Being inside the book converted into a fill only
0.2% of the time within five minutes. The recorded book's mid sits above A's `ssvi` reference by about 2 vol points
on average (A's surface itself sits about 1.3 vol points above DVOL), more at short tenor, but the median is small
and the mean is carried by a few large offsets. **One day proves little**: it is 245 snapshots of a single day,
18 hourly mid-versus-fit comparisons, and 112 comparable fills. Snapshot timing: the recorder floors the timestamp
to the 5-minute boundary and fetches the books a few seconds later, so a snapshot shows the book slightly after its
`ts`; this is not corrected.

## Second forward check: is the edge real?

Pre-registered in [docs/forward-extension.md](docs/forward-extension.md) (`f5f995e`) before the data was read. It takes
the simulated fills of the next two complete recorded days, 2026-12-20 and 12-21, and values each against the mid of
the recorded Deribit book instead of the model's `ssvi` reference. Same frozen configuration and code.

| USD per fill, before fees | against `ssvi` | against the recorded mid | fills |
|---|---:|---:|---:|
| **12-20 and 12-21 (primary)** | +36.0 [23.7, 49.3] | **-5.7 [-13.2, +2.1]** | 281 |
| 12-20 | +27.2 [18.7, 35.6] | -9.4 [-23.6, +8.3] | 117 |
| 12-21 | +42.2 [22.6, 61.5] | -3.0 [-8.1, +1.8] | 164 |
| 12-19 (seen when the measure was written, not pooled) | +33.7 [25.2, 42.2] | -4.0 [-7.3, -0.9] | 112 |

Brackets are 95% intervals from resampling whole UTC hours (43 hours on the two new days).

- **Pre-registered reading: unresolved.** The interval includes 0, so the sign of the edge against the book is not
  settled.
- **Descriptive:** the model reference credits these fills with 41.7 USD more than the recorded mid does [25.6, 58.2].
  About 35 of that is there against the snapshot before the fill alone, where the mean edge is +1.3 (no interval was
  computed). The other 7 comes from the snapshot after it, where the mean is -8.2, so it is movement between the two
  snapshots rather than reference error. The 35 mixes fit error, an hourly fit and a snapshot that are both slightly old,
  and the tendency to be filled where the reference is most wrong.
- After the option fee the edge against the book is -11.7 [-19.3, -3.7].
- **The first check's measures** (12-20, 12-21): 84% and 76% of fills beat the displayed best, 6.9% and 8.0% of quotes
  sat inside the book, the missed-flow bound is 6.9% and 8.0%, and the book's mid is above `ssvi` by 2.4 and 2.3 vol
  points on average (median 0.4 and 0.3). Beating the displayed best is not a sign of a good fill: 223 of 282 did, but
  only 75 of 281 had a positive edge against the mid.

Limits: two days, simulated fills, and mids up to 5 minutes from the fill. One of the 282 fills had no two-sided book
on both sides and is left out (71 of 183 on 12-19, when the recorder started at 03:35). The replay reproduced all 11,206
fills of the first check (compared on the run host). It includes one of A's zero-price hours, 2026-12-05 09:00. Numbers: `results/forward_extension/BTC/summary.json`.

## Historical quote check: is the design and holdout edge real?

Pre-registered in [docs/tardis-check.md](docs/tardis-check.md) (`96afddb`, amended before scoring in `eacbbf2`). It
values the fills the chosen configuration already produced in the design and holdout runs against the real top of book
just before each print, on the first day of each month from 2024-12 to 2026-11. Nothing was simulated again. Twelve of
the 24 days are in the holdout, so for them this is a post-hoc explanation of a used holdout, not a new test of it.
Quotes: Tardis.dev's free first-of-month files; the licence allows statistics only, so no quotes are in this repository.

| USD per fill, before fees | against `ssvi` | against the real mid just before | fills |
|---|---:|---:|---:|
| **all 24 days (primary)** | +31.1 [25.4, 35.8] | **-3.4 [-9.0, +2.0]** | 2,792 |
| 12 design days | +28.1 [17.9, 36.9] | -2.0 [-6.9, +4.2] | 1,192 |
| 12 holdout days | +33.3 [27.5, 38.2] | -4.5 [-13.6, +4.1] | 1,600 |
| maker fills only | +19.2 [16.0, 22.7] | -1.2 [-8.7, +5.7] | 1,979 |
| crossed fills only | +60.0 [44.7, 73.3] | -8.7 [-14.2, -4.1] | 813 |

Brackets are 95% intervals from resampling whole days.

- **Pre-registered reading: unresolved.** The interval includes 0. There is no evidence of an edge against the market,
  and its upper end is 2 USD per fill where the simulator reported 31.
- **The gap is 34.5 USD per fill [25.3, 43.1],** about the size of the whole reported edge. No information from after the
  fill enters it. It is the distance between the hourly `ssvi` reference and the market at the moments the strategy was
  filled, so it includes stale fits and the tendency to trade where the model is most wrong.
- **After the option fee the edge is negative:** -9.6 [-15.3, -4.0].
- **Against later mids** (not delta-hedged, and including the edge at the fill):

  | USD per fill | at the fill | 60 s later | 300 s later |
  |---|---:|---:|---:|
  | all | -3.4 [-9.0, +2.0] | -8.0 [-12.4, -3.2] | -8.9 [-14.4, -2.4] |
  | maker | -1.2 [-8.7, +5.7] | -12.5 [-18.7, -6.4] | -14.3 [-21.4, -6.5] |
  | crossed | -8.7 [-14.2, -4.1] | +3.1 [-0.5, +8.1] | +4.4 [+0.1, +10.2] |

  On average the price moves against the maker fills and towards the crossed ones.
- **Where maker fills stood in the book just before the print** (1,979): 41% at or beyond the opposite best price, 19%
  inside the spread, 39% at the best price, 1% behind it. A quote at or beyond the opposite best could not have been
  resting beside that book, so 41% of maker fills do not fit the recorded market. Possible causes, not separated here:
  the model priced the option past the market, its inputs were stale, or the market moved within the 1 s latency.

So "it earned a spread and inventory took it back" is a statement about the model's own accounts, not about the market.
This does not change the holdout P&L.

Limits: first days of months only, 24 resampling units; 152 of 2,944 fills are left out because the last book before
them was missing or one-sided, even if an earlier one had both sides (a rule the plan's amendment set before scoring); the fills are the simulator's. Numbers: `results/tardis_check/BTC/summary.json`.

## Provenance and reruns

- The holdout ran **once** (finished 2026-12-20 08:31 UTC) and was not rerun; no number above was changed after
  seeing it. Committed in `ff85611`. The first forward check ran once (`365d725`), and so did the
  second (plan `f5f995e`). The historical quote check was scored once (`eacbbf2`) on the same host, where the saved
  fills are; they are not committed.
- The holdout and first forward runs executed on a host without git (`git_head` is "no-git" in their `summary.json`). The Mac commit synced
  to that host was `f9eaaec`. The code hash recorded, `design_code_sha256` `0cf321ef...`, equals the one frozen on
  design: reproducing it needs `vol-surface` at `51164f8` plus `configs/fees.yaml` from `vol-surface` commit
  `431f46a` (the two differ only in comments; PREREGISTRATION.md 5l).
- Frozen file: `results/design/BTC/frozen.json` (sha256 `21d7207e...`, pinned in `HOLDOUT_UNLOCK`).
- The fill-rule assumptions and the other disclosures are in the [README](README.md) and PREREGISTRATION.md
  section 5.
