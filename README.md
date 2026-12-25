# options-mm

**Question:** can a market maker on Deribit BTC options, quoting into the trades that really happened, make money after
delta hedging and fees?

**Answer: not as specified.** It loses money on a held-out year. The simulator credits each fill with a positive edge
against its own model, and real quotes do not confirm that edge.

| BTC, chosen configuration | mean | 95% CI |
|---|---:|---|
| Net P&L per day, holdout 2025-12-01 to 2026-11-30 (365 days) | **-3,863 USD** | [-5,347, -2,379] |
| Simulator's edge per fill against its own `ssvi` reference (2,792 fills on 24 days) | +31.1 USD | [25.4, 35.8] |
| The same fills against the real mid just before each | **-3.4 USD** | [-9.0, +2.0] |

The 24 days are the first of each month from 2024-12 to 2026-11. Half of them are in the holdout, which had already
been used, so the quote check is a post-hoc look and not a new test. Edges are before fees.

![Holdout: cumulative P&L and its attribution](results/holdout/BTC/figures/cum_pnl_attribution.png)

**A second study asked where such a maker could have an edge.** It values options at the exchange's own mark, fills a
quote only when someone traded at a strictly worse price, and rests far from the mark (60 bp of the index). The plan and
code were committed before the test months were computed. The result is **unresolved**: +1,534 USD a day, 95% interval
[-103, +4,593]. Two crash evenings made more than all of it; the rest of the 19 months lost a little. Close to the mark, a fill earned
11 USD per BTC, then lost 20 to the price and 40 to the fee and hedge. See [docs/backstop.md](docs/backstop.md).

**A third study sold weather options instead.** Kalshi publishes real quotes, trades and settlements for options on tomorrow's high
temperature, so nothing about the market is assumed. Pricing the six brackets of a day with the free official forecast and selling only what
was dear made 25 USD a day on 2024 and 2025. On 2026 it is unresolved at -42 a day [-87, +3]: it made money until spring and lost
from summer on, as the market's prices took in the forecast. See [docs/weather.md](docs/weather.md).

Run the tests (no market data needed; needs [uv](https://docs.astral.sh/uv/) and git):

```bash
git clone https://github.com/zaneyu/options-mm.git
git clone https://github.com/zaneyu/vol-surface.git
git -C vol-surface checkout 51164f847c3753dc12d0ddd7d551a3398a33970f
cd options-mm
uv venv -p 3.13
uv pip install -e ".[dev,viz,backstop]"
.venv/bin/python -m pytest -q
```

The two clones must sit side by side: `uv` takes `volsurface` from `../vol-surface`, as `[tool.uv.sources]` in
`pyproject.toml` says. **Do not use plain `pip install -e .`.** `volsurface` is a declared dependency and pip ignores
`[tool.uv.sources]`, so pip goes to PyPI, where that name belongs to an unrelated package.

## Verdict

The holdout loss is 1.41M in total (HAC t -5.10). The pre-registered Q1 label is "underpowered", because the test's
minimum detectable effect (2,550) was above the effect size it was meant to certify (652), so it would usually fail to
certify an edge of that size (power at that size is about 16%). The label does not make the sign uncertain: the
estimate is decisively negative, as it was on the design year, where all 54 configurations lost money. The pre-registered
reading of the quote check is unresolved: no evidence of a positive average edge. See [RESULTS.md](RESULTS.md) for the
numbers and [PREREGISTRATION.md](PREREGISTRATION.md) for what was frozen before the holdout was unlocked. The design is
in [the spec](docs/superpowers/specs/2026-12-19-options-mm-design.md).

The sibling project [vol-surface](https://github.com/zaneyu/vol-surface) is used as a library for surfaces, pricing,
fees and the ledger.

Deribit publishes no historical option order books, so the simulator never sees the book: the result is a model of what a
quote would have earned against the flow that really traded, under the fill-rule assumptions below. It is a
backtest, not evidence about live trading.

## What it does

- **Flow:** vol-surface's store of option trade prints, grouped into taker orders.
- **Fair value:** vol-surface's hourly SSVI surface or the instrument's own mark IV, repriced at the current forward.
- **Quotes:** fair IV +- a half-spread, shifted by an inventory skew; tick-rounded; withdrawn at limits.
- **Fills:** the fill rule below, at 1 s latency; delta hedged in the perp with a band; Deribit fees.
- **P&L:** USD, with an exact daily identity (edge, Greeks, hedge, costs) valued at the `ssvi` reference.
- **Inference:** one-sided HAC lower bounds, method-matched MDE, three pre-registered questions (Q1 net P&L, Q2
  fair-value source, Q3 inventory skew).
- **Holdout discipline:** a lock in options-mm's own entry points; the holdout ran once and is never rerun to change a
  result.

## Limitations

Fill-rule assumptions first, because the result depends on them most.

- **Optimistic: front of the queue.** A quote strictly inside a real print is assumed to have been first in line,
  and the taker size printed beyond our price is assumed to have traded with us instead. The quote check places the
  1,979 maker fills of its 24 days against the book just before the print:
  - **41% at or beyond the opposite best price.** Such a quote could not have been resting beside that book. The model
    priced past the market, its inputs were stale, or the market moved within the 1 s latency (not separated).
  - **19% strictly inside the spread,** with no displayed queue ahead.
  - **39% at the best price,** behind a displayed queue that the fill rule does not see.
  - **1% behind the best price,** behind better-priced orders.

  The first forward check's "82% of fills beat the displayed best" (one day, 112 fills) also counts quotes at or past
  the opposite side, so it does not show that the queue assumption is harmless. A further optimism: an improving quote
  is assumed to rest untouched until the print.
- **Pessimistic: missed flow.** Takers that a tighter quote would have attracted, but who did not trade at the real
  spread, are missed. The phantom never changes the flow. The forward checks bound this from above at 8.4% of the
  probes on the first day and 7.5% on the two after it.
- **Crossed fills.** When a real print goes through our quote, we trade as a taker. This is priced at the VWAP over
  all the through-prints, with the taker fee, for min(resting, printed size). **This departs from the spec**, which
  says "that print's price". 27.1% of the chosen holdout fills (14,732 of 54,349) are crossed fills. Withdrawing the
  crossed sides instead is a sensitivity row (less bad by 538 USD per day).
- **Optimistic: the price of a crossed fill.** A crossed fill gets the print's price. That is right only if the offer
  behind the print was already resting when our quote arrived. If it arrived later, it would have hit our resting quote
  at our own price, which is worse for us. The simulator always gives the print's price. The size of this effect has not
  been measured, and the withdrawn-crossed-sides row does not measure it.
- **q, the queue share at an equal price,** is 0.5 in the primary run (0 and 1 are sensitivity rows). It is a guess.
- **Underlying staleness.** The underlying comes from the latest option print's `index_price`; when that print is
  more than 60 s old it falls back to the perp 1-minute candle, which is up to about a minute old (3.9% of quoted
  orders on the holdout).
- **vol-surface's fit reads the print `iv` field.** Its reference fit drops prints with `iv <= 0` and its spread proxy
  buckets by `iv`. So `iv` enters the `ssvi` quoting fair (Q2's ssvi side), the ssvi fallback of the mark
  configuration (23.1% of quoted holdout orders), the sizing flow, and the `ssvi` reference that values every position
  and defines `edge_ref`. The anti-goal tests here cover this repository's flow, fair and quote code, not
  vol-surface's use of `iv` inside its fit.
- **vol-surface's holdout was seen before options-mm was frozen.** vol-surface's results on the same holdout year (the
  variance premium and the short-straddle P&L) were seen on 2026-12-19. The options-mm holdout is retrospective and
  guarded, not blind, and its design choices were made by someone who knew how that year went for short option positions.
- **Funding is reported, not netted** (as in vol-surface): -28,735 over the holdout, not in the total.
- **Reference edge may be inflated** by noise in the hourly reference fit; the offsetting loss would then show in the
  vol and hedge terms, not in `edge_ref`. The decomposition cannot separate the two. On 24 days with real
  quotes the reference sat 34.5 USD per fill from the market, in the strategy's favour, at the moments it was filled: as
  much as the whole edge (RESULTS.md, historical
  quote check). Day by day, `edge_ref` and the vega term move against each other (correlation -0.72 in the chosen
  holdout run), which is what such an error booked and then reversed would look like; the cause is not established.
- **Mark IV gap.** Mark IV is NaN for prints in [day - 2 h, day - 1 h) (a gap in the mark source's lookback). Fills in
  that window get no mark-based edge.
- **`inventory_vega` is end of day only.** The vega figure shows the book at 00:00 UTC, so intraday excursions are not
  visible; the limits are checked at every fill.
- **The 5% markout sample.** Theta and vol markouts need a leave-out refit that excludes the fill's own prints, so
  they run on a deterministic 5% sample of taker orders. They are reported as per-fill means and are never summed
  beside edge. Delta markouts use all fills. The two are different populations.
- **A forward-curve bug cost two days of Q2 and six of ETH.** A zero-priced dated-future candle (BTC-15APR26,
  zero-filled before its first print) gave a forward of 0 in vol-surface's curve, a finite value that passed every
  guard. It made the ssvi run's P&L -inf and +inf on 2026-04-11 and 04-12, so Q2 uses 363 days, and the ssvi run
  quoted nothing for 15 hours. The ETH sensitivity row has six NaN days from the same cause. The fix is described in
  RESULTS.md and not applied, because the holdout is single-shot; post hoc, Q2 moves by less than 45 USD at either CI
  endpoint. vol-surface has since fixed the cause and audited its own fits (RESULTS.md).
- **Three amendments were made after seeing the December 2024 bench P&L** (A to C in PREREGISTRATION.md 5e), on design
  data only: no reference surface past the fitted range; sizing scaled by min(Q, m)/m; the markout sample. They cut
  `edge_ref` by 38-76% on the four bench configurations; P&L fell for the mark ones and rose for the two ssvi ones. They
  removed phantom edge and were not tuned toward a positive result.
- **Maker-fee evidence gaps.** There is no archived Deribit fee page before 2025-04-15, so the 3 bps option maker rate
  is carried back unconfirmed to December 2024. vol-surface's 2026 Wayback snapshots were not scraped for the maker
  side. The perp taker fee changed in 2026; its effective date (2026-10-22) was chosen inside an unpublished window
  (PREREGISTRATION.md 5d).
- **Not run on the Mac.** The holdout and forward runs executed on a host without git; their `git_head` is "no-git".
  The Mac commit synced there was `f9eaaec`.
- **The first forward check is one day** (a second adds two). Books were recorded only from
  2026-12-19: "a sanity check, not a calibration".
- **The C++ engine is not used.** The original pitch was a synthetic multi-strike book on the C++ matching engine
  with simulated takers. That was rejected as the primary study: with no historical option books from Deribit, every result would
  describe the invented flow model, a toy rather than evidence. Replaying real prints through a phantom quote is the
  chosen design (spec, "Approaches considered").

## Reproduce

Install as at the top of this file. The committed runs used Python 3.12 with `PYTHONPATH=src:../vol-surface/src`
(vol-surface's package metadata asks for Python 3.13, which the install above and CI use). `../vol-surface` must be at
commit 51164f8. Its data store must hold the trade prints, candles and delivery prices (`VOLSURFACE_DATA`, default
`$HOME/vol-surface-data`).

```bash
export VOLSURFACE_DATA=$HOME/vol-surface-data

# design period 2024-12-01..2025-11-30 (stages: prepare flow sizing bench grid select rolling frozen markouts attribution)
.venv/bin/python scripts/run_design.py --currency BTC --processes 4
.venv/bin/python scripts/run_design.py --currency ETH --processes 4      # ETH runs prepare, flow, sizing only
.venv/bin/python scripts/prereg_tables.py --currency BTC                 # coverage, MDE, size, delta; writes into frozen.json
# commit PREREGISTRATION.md (with the frozen.json sha256 line) and the design results, then:
.venv/bin/python scripts/unlock_holdout.py                               # writes HOLDOUT_UNLOCK (already committed here)

# the holdout and forward checks: single-shot, already run; do not rerun to change a result
.venv/bin/python scripts/run_holdout.py --currency BTC --processes 4
.venv/bin/python scripts/run_forward.py --currency BTC                   # stages: download simulate validate
.venv/bin/python scripts/forward_extension.py --help                     # second forward check (docs/forward-extension.md)

# historical quote check on the saved fills (docs/tardis-check.md); quotes go to $TARDIS_DATA, outside the repository
# needs the runs' fills.parquet files, which are not committed: rerun the design, or point --results at them
.venv/bin/python scripts/tardis_check.py fetch
.venv/bin/python scripts/tardis_check.py score

.venv/bin/python scripts/make_figures.py                                 # four figures into results/holdout/BTC/figures/
.venv/bin/python -m pytest -q && .venv/bin/ruff check .
```

`run_forward.py` downloads trades into `$OPTMM_DATA` (default `~/options-mm-data`) and reads vol-surface's recorded
5-minute books. `run_holdout.py` refuses to run unless `HOLDOUT_UNLOCK` pins the committed `frozen.json` and the
current code hash; it records finished stages in `stages.json` and refuses a rerun. The committed holdout and forward
results were produced on `remote-box`, not on the Mac.

## Layout

- `src/optmm/`: flow, fair value, quoting, the fill rule, the hedger, the book and the attribution identity,
  markouts, inference, the lock and the runner.
- `scripts/`: design, holdout, forward, pre-registration tables, unlock, figures.
- `configs/`: `grid.yaml`, `contracts.yaml`, `fees.yaml`.
- `results/design/`, `results/holdout/`, `results/forward/`, `results/forward_extension/`, `results/tardis_check/`:
  committed outputs; the figures are in
  `results/holdout/BTC/figures/`.
- [`PREREGISTRATION.md`](PREREGISTRATION.md), [`RESULTS.md`](RESULTS.md),
  [the spec](docs/superpowers/specs/2026-12-19-options-mm-design.md).

## Figures

- [`cum_pnl_attribution.png`](results/holdout/BTC/figures/cum_pnl_attribution.png): cumulative P&L over its
  attribution terms.
- [`markout_curve.png`](results/holdout/BTC/figures/markout_curve.png): markouts at 1 m, 5 m, 60 m, H1, H2 by expiry
  bucket.
- [`edge_vs_adverse.png`](results/holdout/BTC/figures/edge_vs_adverse.png): reference edge against the 60 m markout by
  moneyness.
- [`inventory_vega.png`](results/holdout/BTC/figures/inventory_vega.png): end-of-day net vega by bucket against its
  limit.
