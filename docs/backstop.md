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
