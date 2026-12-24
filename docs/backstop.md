# Second study: quote only where nobody else does

Written on 2026-12-24 and committed, with the code it names, before any result after 2025-05-31 was computed.

**Why a second study.** The first strategy quoted every strike close to an hourly model and lost 3,863 USD a day in its
holdout. That result stands. This study changes three things: options are valued at the exchange's own mark, which is
stamped on every public print; a quote is filled only when somebody traded at a strictly worse price; and the question
is where a maker who pays the public fee has any edge at all.

**What was explored.** Only 2024-12-01 to 2025-05-31. Following the live mark, quotes at 1 to 8 bp of the index lose
about as much as the 3 bp fee, and no bucket of price, expiry, delta, size or hour looked reliably better. Quotes far
from the mark did earn money: they fill only when someone sweeps a thin book.

| Width (bp of index) | Fills | USD a day, held to expiry | USD a day, 24 h after each fill |
|---:|---:|---:|---:|
| 20 | 3,591 | +3,683 [561, 6,892] | +77 [-343, 473] |
| 30 | 1,316 | +3,269 [1,323, 5,209] | +318 [74, 554] |
| 40 | 715 | +1,842 [636, 3,064] | +368 [139, 616] |
| **60** | **321** | **+1,357 [565, 2,228]** | **+414 [152, 700]** |
| 80 | 221 | +745 [200, 1,340] | +383 [169, 621] |
| 100 | 162 | +393 [159, 660] | +381 [194, 595] |

These are in-sample and the width was chosen from them. Most of "held to expiry" at the narrow widths is what the
inventory happened to do, not spread. That is why the 24-hour measure is primary and why the width is 60 bp, the best
on it.

**Frozen rules** (`backstop.sim.Rules()` defaults). One bid and one offer 60 bp of the index from the mark in every
listed BTC option, rounded away to the tick; at most 5 BTC per option, side and minute and 10 BTC held per option;
delta hedged with the perpetual at each fill and every half hour when it is off by more than 0.25 BTC; everything held
to expiry. Costs: 3 bp option fee capped at 12.5% of the price, 6 bp on every hedge trade, funding, delivery fees.

**Test period.** 2025-06-01 to 2026-12-23, one run. No rule changes after it, whatever it shows.

**Primary measure.** USD a day, 24 hours after each fill: edge against the mark, less the option fee and opening hedge,
plus the hedged move of the mark. Mean over all calendar days, with a 95% interval from 10,000 resamples of whole weeks
(seed 20261224). The strategy **works on paper** if the interval is above 0, **fails** if below, else **unresolved**.

**Reported whatever they show.** The same dollars held to expiry, with all costs; each of the three periods (rest of
the first design year, the first study's holdout year, December 2026); widths 20 to 100; a stricter version whose vol
comes only from the option's previous print; doubled hedge costs; and the result without its five best days.

**Known limits.** The year from 2025-12-01 was the first study's holdout. It was never used for this strategy, but its
published totals were known. Resting quotes in about a thousand options ties up margin that is not modelled, so there
is no return on capital here. Other makers would react. A mark can be wrong exactly when someone sweeps the book; the
24-hour measure is there to catch that. No real order book is used: the test against one needs Tardis quotes.

# Result

Run once on 2026-12-24, after the plan above was committed (`6c72f5a`). Nothing above this line was changed.

**Unresolved.** +1,534 USD a day 24 hours after each fill, 95% interval [-103, +4,593], on 571 days, 2,071 fills and
2,019 BTC of options. Held to expiry with all costs: +1,837 a day [-113, +5,051], +1.05M in total.

**It is two hours, not a strategy.** Without its five best days the mean is -85 a day [-288, +57].

| Period | Fills | USD a day, 24 h after each fill |
|---|---:|---:|
| 2025-06 to 2025-11 | 416 | +564 [44, 1,538] |
| 2025-12 to 2026-11 (the first study's holdout year) | 446 | -78 [-368, +154] |
| 2026-12-01 to 23 | 1,209 | +34,839 [20, 114,411] |

Bitcoin fell from about 115,000 to 105,000 USD in an hour on 10 October 2025 and from about 48,600 to 41,800 in two on 4 December
2026. Those hours paid about 85,000 and 818,000 USD. The whole test paid 876,000, so the rest of it lost about 26,000.
The +414 a day of the exploration half did not repeat.

**What a fill keeps, by distance from the mark** (USD per BTC of options, test months, 24 hours later):

| Width (bp) | Spread | Option fee | Opening hedge | Price then moves | Kept |
|---:|---:|---:|---:|---:|---:|
| 1 | +10.8 | -22.8 | -16.7 | -20.5 | -49.2 |
| 5 | +34.5 | -22.3 | -23.0 | -51.4 | -62.2 |
| 20 | +122.4 | -20.0 | -21.6 | -92.3 | -11.6 |
| 60 | +345.9 | -18.2 | -15.6 | +115.8 | +428.0 |

Close to the mark the price then moves against the maker by more than the spread earned, before any fee. So a lower fee
tier alone would not have rescued quotes at 1 to 8 bp.

**The other checks the plan asked for** (USD a day, 24 h):

| | Mean | 95% interval |
|---|---:|---|
| Width 20 / 30 / 40 / 50 | -195 / +987 / +1,193 / +1,475 | each includes 0 |
| Width 80 / 100 | +1,432 / +1,099 | each includes 0 |
| Vol only from the option's previous print | +1,252 | [-24, +3,632] |
| Hedge costs doubled | +1,479 | [-123, +4,476] |

**After the fact** (`scripts/backstop_episodes.py`, not in the plan). Without the two crashes (21:00 to
23:00 UTC on 10 October and 22:00 to 24:00 on 4 December) the mean is -46 a day [-247, +112].
The uncapped book reached 1,164 BTC of options, far more than a small maker could margin. Capped at 200 BTC in all it
makes +167 a day [-122, +503] and the December crash pays 43,000 instead of 818,000.

The same breakdown without the two crash windows (`ordinary` in `widths.json`):

| Width (bp) | Spread | Fee and hedge | Price then moves | Kept | Fills |
|---:|---:|---:|---:|---:|---:|
| 1 | +10.8 | -39.7 | -20.6 | -49.4 | 431,249 |
| 5 | +34.1 | -46.0 | -53.2 | -65.1 | 81,226 |
| 20 | +115.8 | -44.6 | -146.1 | -74.9 | 9,025 |
| 60 | +322.2 | -40.2 | -321.0 | -39.0 | 791 |
| 80 | +436.4 | -40.1 | -407.0 | -10.7 | 427 |
| 100 | +551.7 | -39.4 | -392.1 | +120.1 | 303 |

At every distance up to 80 bp the price takes back about what the spread earned or more, and the fee and hedge are then a loss. Only the
few prints more than 100 bp from the mark leave something, on 303 fills in 19 months.

**Reading it.** At public fees, passive quoting in Deribit BTC options had no edge in ordinary markets, near the mark or
far from it. The money is in being there during a crash, with enough capital to keep quoting, and two crashes are too
few to price. In a crash the exchange's mark, its order limits and its uptime are also least reliable, and none of that
is in this simulation.
