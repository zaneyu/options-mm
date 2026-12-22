# Historical quote check: is the design and holdout edge real?

Written on 2026-12-22 and committed before any of these quotes was downloaded or read.

**Question.** On the design and holdout years the simulator credits its fills with a positive edge against its own
`ssvi` reference. Does that edge survive against the real order book at the moment of each fill?

**Data.** Tardis.dev's free first-of-month files of tick-by-tick top-of-book Deribit option quotes: 24 days, 2024-12-01
to 2026-11-01. Twelve are design days (2024-12 to 2025-11) and **twelve fall inside the holdout** (2025-12-01 to
2026-11-01). The licence allows publishing statistics, not quotes, so only aggregates are committed.

**What is reused.** The fills the chosen configuration (`BTC_mark_h4_k1_b2_L1_q0.5_ct_c0`) already produced in the one
design run and the one holdout run. Nothing is simulated again, no parameter is chosen or changed, and no holdout
number is replaced. For the holdout days this is a post-hoc analysis of a holdout that has been used: it can explain
that result, not confirm it.

**What was already seen.** All published design and holdout results, and the edge on 2026-12-19, 20 and 21 against
5-minute snapshots of the book ([forward-extension.md](forward-extension.md)): about -3 to -9 USD per fill against the
mid, where the reference said +27 to +42. That is why this test exists. I expect the edge here to be far below the
reference and cannot call its sign.

**Primary measure.** Over all fills of the 24 days, the mean of `our_side * (mid - price) * S * qty` in USD before fees,
where `mid` is the middle of the last two-sided top of book with an exchange time strictly before the print. No
information from after the fill enters. 95% percentile interval from 10,000 resamples of whole days, seed 20261222.
Above 0 the edge is **positive**, below 0 **negative**, otherwise **unresolved**.

**Secondary, descriptive.**

- The gap (edge against `ssvi` minus edge against the mid), with the same interval.
- Edge net of the option fee; marks against the mid 60 s and 300 s after the fill, not delta-hedged.
- Where our price stood in the book just before the print: behind the best, at it, inside the spread, or through the
  opposite side. A quote at or through the opposite side could not have rested there as a maker order.
- All of it by design and holdout days, and by maker and crossed fills.

**Limits known now.** One day a month, always the first. 24 resampling units, 12 per half. Fills with no two-sided
book before them are left out and counted. The fills are the simulator's, so this tests their value and their place in
the book, not the flow they would have attracted.

## Amendment, 2026-12-22, before scoring

A review of the script, made while the files were downloading and before any fill was valued, changed three things. The
primary formula is the same; the third point changes which fills it covers.

- **Place in the book is reported for maker fills only,** as counts. A crossed fill is a take at the print's own price,
  so it sits at the far side of the book, and has a negative edge against the mid, almost by construction. Crossed fills
  stay in the primary measure because they are in the reported edge too; read the maker-only row for what quoting earned.
- **"Through the opposite side" means the market had moved through our price** within the 1 s latency, or that the
  model priced the option past the market. It does not show the quote could never have been posted.
- **One-sided books:** the last book before the print is used, and a fill is left out if that book is one-sided, even
  when an earlier one had both sides. Prices are compared with a tolerance of 1e-9 coin.

(The commit before this one, `488901e`, carries this amendment's message but only made the download follow a redirect.)
