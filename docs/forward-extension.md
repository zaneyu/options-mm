# Second forward check: is the simulated edge real?

Written on 2026-12-22, and committed before the books, trades or fills of 2026-12-20 and 2026-12-21 were read.

**Question.** RESULTS.md reports a positive edge per fill, measured against the model's own `ssvi` reference. Does it
survive when the same fills are measured against the mid of the recorded Deribit book?

**What was already seen.** The code (`scripts/forward_extension.py`) was developed on 2026-12-19, the one day the
first forward check used. On its 112 fills with a two-sided book just before and just after:

| USD per fill, 2026-12-19 | mean | 95% CI |
|---|---:|---:|
| edge against the model's `ssvi` reference | +33.7 | [25.2, 42.2] |
| edge against the recorded mid | -4.0 | [-7.3, -0.9] |

So the hypothesis comes from that day. That day is reported next to the new ones and never pooled with them.

**Data.** The two complete recorded days after it: 2026-12-20 (Sunday) and 2026-12-21 (Monday). Trades come from
Deribit's public API. The frozen chosen configuration is replayed from 2026-12-01 to 2026-12-21 with the frozen code
(`design_code_sha256` `0cf321ef...`), so inventory carries in as it did in the first check. No parameter changes.

**Primary measure.** Mean over the fills of 12-20 and 12-21 pooled of `our_side * (mid - price) * S * qty`, in USD and
before fees. `mid` is interpolated in time between the snapshots just before and just after the fill (each within 5
minutes, two-sided). 95% percentile interval from 10,000 resamples of whole UTC hours, seed 20261222.

- Interval above 0: the edge against the book is **positive**.
- Interval below 0: it is **negative**, so the reported edge is an artefact of the reference on these days.
- Otherwise **unresolved**.

**Secondary, descriptive.** The offset (edge against `ssvi` minus edge against the mid) with the same interval; the
edge against the snapshot before and after alone; the edge net of the option fee; and the first check's own measures
(share of fills beating the displayed best, share of quotes inside the book, missed-flow bound, mid minus `ssvi` IV)
for each day.

**Limits known now.** Two days with few independent hours. The interpolated mid uses a snapshot up to 5 minutes after
the fill. Fills without two-sided books on both sides are left out, and their share is reported. The fills are still
simulated: this checks how they are valued, not whether they would have happened. Neither the holdout nor its P&L is
re-run or changed, whatever this shows.
