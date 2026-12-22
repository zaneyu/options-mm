# options-mm

A replay simulator for market making on Deribit BTC options. It quotes a phantom two-sided market on every option in
scope, fills it against the real taker prints, hedges the delta in the perp, and attributes the P&L. It uses the
sibling project [`../vol-surface`](../vol-surface) (A) as a library for surfaces, pricing, fees and the ledger.

**Verdict:** the strategy as specified **loses money out of sample**. On the BTC holdout (2025-12-01 to 2026-11-30,
365 days) the chosen configuration lost a mean of 3,863 USD per day (two-sided 95% CI [-5,347, -2,379], HAC t -5.10),
1.41M in total. The pre-registered Q1 label is "underpowered", because the test's minimum detectable effect (2,550)
was above the effect size it was meant to certify (652), so it would usually fail to certify an edge of that size (power at that size is about 16%). The
label does not make the sign uncertain: the estimate is decisively negative, as it was on the design year, where all
54 configurations lost money. The simulator's own accounts show a positive edge per fill, but against its own model.
Checked against real quotes on 24 first-of-month days (2,792 fills, half the days in the used holdout), the edge falls
from +31.1 to **-3.4 USD per fill** (95% CI [-9.0, +2.0]). The pre-registered reading is unresolved: no evidence of a
positive average edge. See [RESULTS.md](RESULTS.md) for the
numbers and [PREREGISTRATION.md](PREREGISTRATION.md) for what was frozen before the holdout was unlocked. The design is in
[the spec](docs/superpowers/specs/2026-12-19-options-mm-design.md).

Deribit publishes no historical option order books, so the simulator never sees the book: the result is a model of what a
quote would have earned against the flow that really traded, under the fill-rule assumptions below. It is a
backtest, not evidence about live trading.

## What it does

- **Flow:** A's store of option trade prints, grouped into taker orders.
- **Fair value:** A's hourly SSVI surface or the instrument's own mark IV, repriced at the current forward.
- **Quotes:** fair IV +- a half-spread, shifted by an inventory skew; tick-rounded; withdrawn at limits.
- **Fills:** the fill rule below, at 1 s latency; delta hedged in the perp with a band; Deribit fees.
- **P&L:** USD, with an exact daily identity (edge, Greeks, hedge, costs) valued at the `ssvi` reference.
- **Inference:** one-sided HAC lower bounds, method-matched MDE, three pre-registered questions (Q1 net P&L, Q2
  fair-value source, Q3 inventory skew).
- **Holdout discipline:** a lock in B's own entry points; the holdout ran once and is never rerun to change a
  result.

## Limitations

Fill-rule assumptions first, because the result depends on them most.

- **Optimistic: front of the queue.** A quote strictly inside a real print is assumed to have been first in line,
  and the taker size printed beyond our price is assumed to have traded with us instead. The first forward check
  (RESULTS.md) found 82% of simulated fills priced better than the displayed best, so no displayed queue stood ahead of them
  (against real quotes on 24 days, 39% of maker fills were at the best price instead, where there is one); the
  optimism is that an improving quote rests untouched until the print, judged against snapshots up to 5 minutes old
  (one day of books).
- **Pessimistic: missed flow.** Takers that a tighter quote would have attracted, but who did not trade at the real
  spread, are missed. The phantom never changes the flow. The forward checks bound this from above at 8.4% of the
  probes on the first day and 7.5% on the two after it.
- **Crossed fills.** When a real print goes through our quote, we trade as a taker. This is priced at the VWAP over
  all the through-prints, with the taker fee, for min(resting, printed size). **This departs from the spec**, which
  says "that print's price". 27.1% of the chosen holdout fills (14,732 of 54,349) are crossed fills. Withdrawing the
  crossed sides instead is a sensitivity row (less bad by 538 USD per day).
- **q, the queue share at an equal price,** is 0.5 in the primary run (0 and 1 are sensitivity rows). It is a guess.
- **Underlying staleness.** The underlying comes from the latest option print's `index_price`; when that print is
  more than 60 s old it falls back to the perp 1-minute candle, which is up to about a minute old (3.9% of quoted
  orders on the holdout).
- **A's fit reads the print `iv` field.** A's reference fit drops prints with `iv <= 0` and its spread proxy buckets
  by `iv`. So `iv` enters the `ssvi` quoting fair (Q2's ssvi side), the ssvi fallback of the mark configuration
  (23.1% of quoted holdout orders), the sizing flow, and the `ssvi` reference that values every position and defines
  `edge_ref`. B's anti-goal tests cover B's flow, fair and quote code, not A's use of `iv` inside its fit.
- **A's holdout was seen before B was frozen.** A's results on the same holdout year (the variance premium and the
  short-straddle P&L) were seen on 2026-12-19. B's holdout is retrospective and guarded, not blind, and its design
  choices were made by someone who knew how that year went for short option positions.
- **Funding is reported, not netted** (as in A): -28,735 over the holdout, not in the total.
- **Reference edge may be inflated** by noise in the hourly reference fit; the offsetting loss would then show in the
  vol and hedge terms, not in `edge_ref`. The decomposition cannot separate the two. On 24 days with real
  quotes the reference sat 34.5 USD per fill from the market, in the strategy's favour, at the moments it was filled: as
  much as the whole edge (RESULTS.md, historical
  quote check).
- **Mark IV gap.** Mark IV is NaN for prints in [day - 2 h, day - 1 h) (a gap in the mark source's lookback). Fills in
  that window get no mark-based edge.
- **`inventory_vega` is end of day only.** The vega figure shows the book at 00:00 UTC, so intraday excursions are not
  visible; the limits are checked at every fill.
- **The 5% markout sample.** Theta and vol markouts need a leave-out refit that excludes the fill's own prints, so
  they run on a deterministic 5% sample of taker orders. They are reported as per-fill means and are never summed
  beside edge. Delta markouts use all fills. The two are different populations.
- **A forward-curve bug cost two days of Q2 and six of ETH.** A zero-priced dated-future candle (BTC-15APR26,
  zero-filled before its first print) gave a forward of 0 in A's curve, a finite value that passed every guard. It
  made the ssvi run's P&L -inf and +inf on 2026-04-11 and 04-12, so Q2 uses 363 days, and the ssvi run quoted
  nothing for 15 hours. The ETH sensitivity row has six NaN days from the same cause. The fix is described in
  RESULTS.md and not applied, because the holdout is single-shot; post hoc, Q2 moves by less than 45 USD at either
  CI endpoint. A has since fixed the cause and audited its own fits (RESULTS.md).
- **Amendments A to C were made after seeing the December 2024 bench P&L,** on design data only: A, no reference
  surface past the fitted range; B, sizing scaled by min(Q, m)/m; C, the markout sample. They cut `edge_ref` by 38-76%
  on the four bench configurations; P&L fell for the mark ones and rose for the two ssvi ones. They removed phantom
  edge and were not tuned toward a positive result (PREREGISTRATION.md 5e).
- **Maker-fee evidence gaps.** There is no archived Deribit fee page before 2025-04-15, so the 3 bps option maker
  rate is carried back unconfirmed to December 2024. A's 2026 Wayback snapshots were not scraped for the maker side.
  The perp taker fee changed in 2026; its effective date (2026-10-22) was chosen inside an unpublished window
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

Python 3.12 or later. `A` (`../vol-surface`, at commit 51164f8) is used from source through `PYTHONPATH`, not pip-installed (A's
package metadata asks for Python 3.13; the runs used 3.12). Its data store must hold the
trade prints, candles and delivery prices (`VOLSURFACE_DATA`, A's default is `$HOME/vol-surface-data`).

```bash
python -m venv .venv && .venv/bin/pip install -e ".[dev,viz]"
export PYTHONPATH=src:../vol-surface/src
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

`run_forward.py` downloads trades into `$OPTMM_DATA` (default `~/options-mm-data`) and reads A's recorded 5-minute
books. `run_holdout.py` refuses to run unless `HOLDOUT_UNLOCK` pins the committed `frozen.json` and the current
code hash; it records finished stages in `stages.json` and refuses a rerun. The committed holdout and forward results were produced on
`remote-box`, not on the Mac.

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
