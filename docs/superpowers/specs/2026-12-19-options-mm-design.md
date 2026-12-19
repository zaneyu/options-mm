# Options market making on Deribit BTC/ETH flow — design

Status: design approved by controller ruling (the user delegated every decision,
2026-12-19). Builder check run before planning.

## Intent

Project A (`~/vol-surface`) asks whether option *buyers* overpay: the
variance risk premium. Project B asks the market maker's question: **quoting
both sides of the Deribit option book from a fitted surface, does the spread
earned exceed what informed flow takes back plus the cost of hedging and
carrying the Greeks?** An options trader at a market maker is paid for exactly
this judgement. The orderbook repo (`~/orderbook`) answered it for NASDAQ
equities (no: adverse selection eats the spread at realistic latency). B asks
it for crypto options, where spreads are wide in vol terms and flow is thin.

Why it matters for the résumé: it shows options-market-making mechanics on
real data — fair value from a surface, quoting in vol space, inventory in
Greek space, delta hedging, fill-level P&L attribution — with the same
pre-registered honesty as A and the orderbook studies.

## Goals

1. A replay simulator that runs phantom two-sided quotes on every listed
   option in scope against **every real Deribit taker print**, with an
   explicit, tested fill rule, latency, fees, tick rounding and position
   limits.
2. A P&L attribution per fill and per day that separates:
   - **edge**: fill price vs fair at fill;
   - **adverse selection**: the reference value's move against the fill.
     Delta markouts are taken at 1, 5 and 60 minutes; theta and vol
     markouts at the first and second hourly fit after the fill;
   - **inventory carry**: the hedged position's gamma, theta and vega P&L
     between fills (reusing A's attribution);
   - **costs**: option fees, perp hedge fees and slippage, settlement fees.
3. Three research questions, pre-registered:
   - **Q1 (primary):** does the frozen strategy earn positive mean daily net
     P&L on the holdout?
   - **Q2:** does A's own SSVI surface beat Deribit's mark (the IV implied
     by its published `mark_price`) as the fair value (paired daily P&L
     difference)?
   - **Q3:** does inventory skewing in vega space (shading quotes by the
     book's vega per expiry bucket) reduce P&L variance without losing more
     than a pre-set margin of mean P&L?
4. Descriptive results by moneyness, tenor, trade size and time of day: where
   in the surface the flow is informed.
5. Forward validation of the fill rule against the recorded 5-minute Deribit
   books (from 2026-12-19), using a forward trade download for the same days
   (see Fill rule).

## Non-goals

- Not a live trading system or a latency study. Latency is a parameter (one
  second and up), not a microsecond race.
- No multi-agent market simulation and no synthetic flow. All flow is real.
- No exotic or combo quoting. Block trades are excluded from the flow.
- No optimal-control derivation. The quoting rule is a transparent
  parametric rule chosen on the design period.

## Anti-goals (failure even if it runs)

- A fill model that lets the phantom trade with flow that would not have
  reached it, without saying so. Every fill-rule assumption is named, tested
  and given a sensitivity row.
- Using any information at quote time that was not public `L` seconds
  earlier. That includes the trade's own `mark_price` and `iv` fields.
- A headline P&L that hides the adverse-selection and inventory terms behind
  a total.
- Choosing parameters on the holdout, or re-running it until it looks good.

## Approaches considered

1. **Synthetic multi-strike order book on the C++ engine with simulated
   takers** (the original pitch). Rejected as the primary study: Deribit
   publishes no historical option order books, so every result would be a
   property of the invented flow model. A toy, not evidence.
2. **Phantom-quote replay against real Deribit option prints** (chosen).
   This is the orderbook repo's MM methodology, moved to options:
   - the phantom never changes the flow;
   - fills follow a stated trade-through rule;
   - markouts measure adverse selection.
   It reuses A's downloaded data (8.1M design and 5.2M holdout option
   trades), its pricing conventions, surface fits, forward and ledger. The
   cost: the fill rule is an assumption. With no historical book it cannot
   be validated on history, only on the forward recorder.
3. **Replay against the recorded 5-minute books only.** It is the most
   faithful fill model, but it has weeks of data where months are needed. It
   is used as validation (Goal 5), not as the study.

The C++ engine is not used. That is stated in the README rather than forced
in.

## Data and splits

- **Flow:** A's store (`volsurface.store.load_trades`). Fields: `ts`,
  `timestamp`, `trade_id`, `trade_seq`, `instrument_name`, `direction`
  (taker side), `amount`, `price` (coin), `index_price`, `mark_price`, `iv`
  (the IV of the traded price, not a mark), `block_trade_id`, `combo_id`,
  `expiry`, `strike`, `opt_kind`.
  - Rows with `block_trade_id` set are excluded.
  - Combo legs (`combo_id` set) are excluded from the primary run and
    included in a sensitivity row.
  - Prints with the same instrument, the same direction and the same
    millisecond are one **taker order**, with its prints kept as a list of
    (price, size).
  - Orders are processed in (`timestamp`, the integer suffix of the
    smallest `trade_id`) order; `trade_id` is stored as the API string.
    `trade_seq` is per instrument and is not a global key.
- **Underlying:** perp 1-minute candles and the USDC spot candles, as in A,
  plus the `index_price` field of option prints (see Fair value).
- **Splits** reuse A's dates. B simulates calendar days.
  - Design days run 2024-12-01..2025-11-30, including A's gap split. The
    terminal design mark is at 2025-11-30 23:00, with that hour's fit and
    the underlying at ≤ 23:59:59. Nothing reads 2025-12-01.
  - Holdout days run 2025-12-01..2026-11-30.
  - Forward days run from 2026-12-01.
  - Each split starts with a flat book. At a split's last day the open book
    is marked (see P&L) and not carried. No markout or mark reads across a
    split edge; markouts that would are truncated and counted.
- **B's own guard:** A's lock no longer protects anything (A's
  `HOLDOUT_UNLOCK` exists). B enforces its own lock at every B entry point
  on dates (start, end, markout horizon) before any call into A or any read
  of A's cache.
  - It refuses holdout and forward dates (≥ 2025-12-01) unless
    `~/options-mm/HOLDOUT_UNLOCK` exists.
  - It has the same commit-order CI check as A, against B's own
    `PREREGISTRATION.md`.
  - A test sets `volsurface.periods.is_unlocked` to False and makes the
    `store` loaders raise on holdout dates, then runs the full design
    pipeline.
- **Disclosure (goes in B's prereg):** A's holdout was unlocked and its
  results seen on 2026-12-19, before B's design was frozen. Those results
  (the VRP and the short-straddle P&L) bear on B's inventory-carry term,
  and so on Q1's total. The prereg says so. Q1 is reported with its
  decomposition, and with the spread-capture estimate that excludes
  inventory terms (Holdout decision rules).
- One simulated "day" is one UTC day. The book can carry inventory
  overnight; it is marked at 00:00 UTC for the daily P&L series.

## Fair value at quote time

A quote for instrument `i` posted at time `t` uses only information
time-stamped `≤ t − L`. The latency `L` is 1 s in the primary run, with
sensitivity at 5 s and 60 s.

- **Underlying:** the `index_price` of the most recent print of any option
  in the currency at `≤ t − L`, times the hour's basis
  `F_H(e) / index_price` of the last print `≤ H`. It
  falls back to the perp-scaled forward (A's convention: the close of the
  last 1-minute candle ending `≤ t − L`) when that print is older than
  60 s.
  - The share of quotes on each source is reported.
  - The README states the remaining staleness: the 1-minute perp fallback
    is up to about a minute old.
- **Fair IV, two sources** (Q2 compares them):
  - `ssvi`: A's hourly SSVI fit at the frozen `SnapshotCfg` (`window_h = 1`),
    from the last hour fully closed before `t − L`. It is read sticky-strike:
    `k = ln(K / F_H(e))` against the snapshot's own forward `F_H(e)`. Only
    the pricing forward moves with the underlying.
  - `mark`: the IV inverted from the `mark_price` of the instrument's most
    recent print at `≤ t − L`, no older than 60 min. It is inverted on the
    OTM leg with the forward at that print's own time (as A's
    `snapshot.mark_iv_rmse`), then repriced at the current forward,
    sticky-strike. With no fresh print it falls back to `ssvi`, and the
    fallback share is reported.
  - The trade `iv` field is never used as a fair value. The order being
    filled is never its own source.
- **Fair price:** Black-76 on the forward in coin units, exactly as A prices
  (r = 0, 365-day year, 08:00 UTC expiry).
- **Unfitted expiries:** A's snapshot drops expiries with T < 2 days and some
  thin ones. Their `ssvi` IV is A's `theta_at` interpolation or
  extrapolation. The share of fills on expiries not fitted in that hour's
  snapshot is reported per bucket.

## Quoting rule

For every instrument in scope, at time `t`:

- **Scope:** expiries with 2 days ≤ T ≤ 120 days, and `|log(K/F)| ≤ 0.35`.
  The instrument must have printed at least once in the previous 7 days.
- **Quote in vol space:**
  - bid IV = `σ_fair − h − s_i`, ask IV = `σ_fair + h − s_i`;
  - `h` is the half-spread in vol points;
  - `s_i = κ · V_b / V_ref` is the inventory skew. `V_b` is the book's net
    vega in the instrument's expiry bucket (buckets: ≤ 7 d, 7–30 d,
    30–120 d). `V_ref` is the vega limit of that bucket.
- Prices: Black-76 at the bid and ask IV. The bid is rounded down and the
  ask up to the tick grid. The builder confirms Deribit's option tick-size
  steps from `get_instrument` and records them in B's own
  `configs/contracts.yaml`; A's file is flat at 0.0001.
- Skew is capped, `|s_i| ≤ h`, so a side moves at most to fair. After
  rounding, each side is at least one tick from the other.
- **Crossed quotes:** a side can still cross the real market when fair is
  off, because the real book is not seen on history. A side is flagged
  *crossed* when an opposite-direction print occurs through it: a taker
  buy at `p <` our bid, or a taker sell at `p >` our ask. A crossed side
  trades at once as a taker at that print's price, for
  `min(resting, print size)`. It pays the taker fee and is booked in the
  identity as a fill with its own `edge_ref`. The share of crossed fills is
  reported per fair source and bucket, as a named fill-rule assumption,
  with a sensitivity row in which crossed sides are withdrawn instead.
- **Size:** `Q` contracts per side; 1 BTC or 10 ETH in the primary run.
- **Limits:** a side is withdrawn if its fill would push the bucket's
  `|V_b|` past `V_ref`. The same applies to the total `|Γ|` limit and the
  per-instrument position limit `±10Q`.
- **Not quoted** when the fair IV source is missing, the underlying is stale
  (no print and no perp candle in the last 5 min), or T < 2 days.
- **Quote in force and depletion:** the quote in force when a taker order
  arrives at `t` is recomputed from information `≤ t − L`. This is
  continuous requoting with latency `L`. The only state carried between
  orders is depletion: a side filled for `f` at `t_f` rests at `Q − f`
  (cumulative) until `t_f + L`, when it returns to full size with skew and
  limits recomputed.

## Fill rule (the central assumption)

A real taker order on instrument `i` (side `d`, prints at prices `p_1 … p_n`
with sizes `A_1 … A_n`, time `t`) is checked against the phantom quote
resting at `t`:

- **Taker buy** against our ask `a`, with `p_max` its worst printed price:
  - no fill if `a > p_max`;
  - otherwise the taker reaches our price after the size it printed at
    prices strictly better than `a`. We fill
    `min(resting, max(0, A_total − Σ_{p_j < a} A_j − (1 − q)·Σ_{p_j = a} A_j))`
    at `a`. `q` is the queue share at an equal price: 0.5 in the primary
    run, 0 and 1 as sensitivity rows.
- **Taker sell** is symmetric against our bid.
- The phantom never changes the flow. Two assumptions follow, and the write-up
  names both:
  - **Optimistic:** a quote strictly inside a print is assumed to have been
    at the front of the book. The taker size printed beyond our price is
    assumed to have traded with us instead.
  - **Pessimistic:** takers that a tighter quote would have attracted, but
    who did not trade at the real spread, are missed.
- One taker order fills at most one side once. Inventory updates before
  the next order.
- **Forward validation (Goal 5):** B downloads trades for the recorder's
  days (≥ 2026-12-19) with A's `download` module, into B's own forward
  partition. It reports:
  - the share of simulated fills whose phantom price beat the best bid/ask
    recorded at or before the fill;
  - the share of 5-minute snapshots in which each phantom side was inside
    the recorded best bid/ask (competitiveness);
  - the fill rate conditional on being inside.
  The missed-flow bias is estimated from the last two. With only weeks of
  data, this is a sanity check, not a calibration.

## Hedging and costs

- **Units and collateral:** P&L is in USD at spot S. The ledger starts at
  `coin_balance = 0`, as in A's `straddle.py`; premiums and fees flow into
  it, so collateral is never hedged.
- **Delta:** the book's coin delta (A's `ledger.hedge_delta`) is checked
  after every fill and on every minute candle. When `|δ|` exceeds a band
  `b·Q_total` it is hedged in the perp at the next candle close. `Q_total`
  is 1 BTC or 10 ETH, and `b` is chosen on design from {0.5, 1, 2}.
  Execution costs 1 tick of slippage plus the taker fee, exactly as in A.
- **Option fees:** A's `fees.yaml` covers the taker side only. The builder
  confirms Deribit's option maker fee (scraped with the local firecrawl
  tool, plus Wayback snapshots, as A did) and adds it to B's own fee
  config. Settlement uses A's delivery-fee rule, including the
  daily-option exemption.
- **Expiry:** positions settle at A's delivery prices before the next
  attribution step.
- **Funding:** perp funding is reported, not netted, as in A.

## P&L attribution

- **Reference value:** every strategy's book is valued with the same `ssvi`
  reference: A's fit for the hour, at the current underlying. This applies
  to marks, attribution and terminal value, so the mark strategy cannot
  mark its own homework.
- **The identity:** daily P&L =
  - Σ over fills of `edge_ref = ±(fill − ssvi_fair_t)`, plus
  - Σ over steps of `attribution.step`, all nine terms (delta, gamma, theta,
    vega, vanna, volga, carry, residual, hedge), plus
  - Σ settlement, plus
  - Σ hedge basis = Σ contracts·(S_exec / P_exec − 1) at each hedge, plus
  - costs (option fees, hedge fees and slippage, delivery fees).
  - Units: USD. `edge_ref` is converted at `S_t`. `S` is the `index_price`
    of the latest print at or before the event time, falling back to the
    USDC 1-minute close. One valuation function (reference fit, `S` and `F`
    at the event time, not `t − L`) gives `edge_ref`, the step endpoints
    and settlement.
  Steps run between consecutive events: a fill, a hedge, an hour boundary,
  00:00, and the 08:00 expiry, which settles first. Within a step the
  position is fixed, as `step` assumes. A planted test checks the identity
  to 1e-9 with fills inside the hour, an expiry and a hedge with P ≠ S.
- **Diagnostics outside the identity:**
  - edge against the strategy's own fair;
  - edge against the mark-IV fair, and the forward recorder's mid-vs-`ssvi`
    offset. A's trade-based surface sits about 1.3 vol points above
    Deribit's DVOL, so `ssvi` may sit above mid.
  - **markouts:**
    - delta markouts at 1, 5 and 60 minutes: underlying move × delta at fill;
    - theta (at constant σ) and vol markouts at the first and second hourly
      fit after the fill only, because the surface changes only hourly. The
      reference fit is recomputed without the filled taker order's own
      prints. These leave-out refits are computed only for the frozen
      configurations (holdout, and design for the chosen one), cached by
      (hour, taker-order id) and shared across configurations. Grid
      selection never uses vol markouts.
- **Terminal book:** Q1 values the holdout's last-day book at the
  reference. Liquidation, crossing `h`, is a labelled sensitivity.
- **Performance:** attribution is vectorised over positions in B and checked
  to 1e-9 against `attribution.step` on random books. A benchmark on one
  design month gates the full grid.

## Design-period selection

- **Sizing (fixed before the grid):** `V_ref` per bucket = 5 × the median
  design daily |vega| of taker flow in the bucket × `Q` / the median taker
  size. The Γ limit is set the same way. Both are recorded in the prereg.
- **Grid:**
  - fair source {ssvi, mark};
  - `h` ∈ {1, 2, 4} vol points;
  - `κ` ∈ {0, 1, 3} vol points at the limit;
  - hedge band `b` ∈ {0.5, 1, 2}.
  That is 54 configurations at `L` = 1 s, `q` = 0.5.
- **Criterion:** the final pick is the highest full-design HAC t of mean
  daily net P&L (Newey-West, 5 lags). Rolling-origin results (expanding
  window, monthly origins) are reported as the design out-of-sample
  estimate. That estimate and the 54-way selection are both disclosed, so
  the design t is not read as evidence. A configuration with fewer than 95%
  of the best one's fill-days is excluded.
- **Frozen for the holdout:**
  - the chosen configuration;
  - the best configuration within the other fair source, for Q2;
  - the chosen configuration at `κ = 0` and at `κ_alt`, for Q3. `κ_alt` is
    the chosen κ if it is > 0, else 1.

## Holdout decision rules (pre-registered in B's PREREGISTRATION.md)

- **Inference method:**
  - Primary: HAC t on daily P&L (5 lags).
  - Before unlock, a coverage check: resample design daily P&L with a
    stationary bootstrap of mean block 5, centred, at holdout length. If the
    HAC bound covers less than 90% of the time, switch to non-overlapping
    weekly means with a t-test.
  - Size under skew is checked as in A: iid resampling of centred design
    values gives the false-positive rate of the nominal bound and a
    size-corrected critical value. The size-corrected bound is reported as
    secondary.
- **Q1:**
  - H0: mean daily net P&L ≤ 0; one-sided.
  - "Edge exists" if the one-sided 95% lower bound on the holdout is above 0.
  - δ = 10% of the design mean daily |`edge_ref`|. If that is 0, Q1 is
    reported as "undetermined".
  - The MDE is method-matched, as in A, implemented in B with 5 HAC lags
    (A's `stats.mde` hard-codes 30). The outcomes are "edge exists",
    "no evidence" or "underpowered".
  - Secondary pre-registered estimates, each with a CI:
    - daily Σ `edge_ref` − option fees, labelled "spread capture before
      inventory";
    - the same plus hedge costs, hedge basis and the theta + gamma terms,
      labelled "plus short-gamma carry, which includes the variance
      premium".
- **Q2:** a two-sided paired test on daily P&L of the two within-source
  best configurations, HAC. It is reported as an estimate with a CI, and is
  not a claim unless the CI excludes 0.
- **Q3:** "skew helps" if both hold:
  - the stationary-bootstrap 95% upper bound of SD(κ_alt)/SD(κ=0) is
    below 1;
  - the one-sided 95% lower bound of mean(κ_alt) − mean(κ=0) is above
    −δ_Q3, with δ_Q3 = δ.
  Otherwise the result is "no evidence" if the mean-difference MDE is at
  most δ, and "underpowered" if not. The bootstrap resamples days jointly
  for both series, with mean block 5.
- **Descriptive:** edge and markouts by moneyness and tenor bucket, by taker
  size decile and by hour of day; the q and L sensitivity rows; combo
  inclusion; ETH. None of these is a claim.

## Outputs

- `results/design/`: grid, selection, power, coverage, attribution.
- `results/holdout/`, `RESULTS.md`, figures:
  - cumulative P&L with its attribution stack;
  - a markout curve by bucket;
  - an edge vs adverse-selection scatter by moneyness;
  - inventory vega through time.
- `README.md`: the verdict first, then limitations, with the fill rule's
  assumptions first among them.

## Build conventions

- **Repo and environment:** a new repo `~/options-mm`, Python package
  `optmm`, `src/` layout. Python ≥ 3.12, because remote-box has 3.12.
  A declares `>=3.13`, so on the box A is used through `PYTHONPATH`, as A's
  own runs are; B's `pyproject` lists A as a path dependency for the Mac.
- **A as a dependency:** depends on `~/vol-surface` as an editable path
  dependency. It imports A's `black76`, `store`, `snapshot`, `forward`,
  `ledger`, `attribution`, `costs`, `stats` and `periods`, and does not copy
  them. Code that needs changing in A becomes a new function in B; A's
  locked files are not edited.
- **Tooling:** pytest and ruff. Commit after each task. No Claude
  trailers.
- **Performance:** a pure-Python event loop over taker orders, with the
  fair-IV inputs precomputed per minute and per hour and Black-76 calls
  vectorised per batch. The target is about 1 minute per
  configuration-month on one core. The full grid (54 × 12 months) runs on
  remote-box with 4 processes, one configuration per process.
- **Tests that pin the anti-goals:**
  - the fill rule (strict inside, equal with q, outside, size consumed at
    better prices, one side only, depletion until `fill time + L`);
  - no use of a print's own mark or IV, and of the `iv` field at all;
  - latency (a quote built at `t` ignores data after `t − L`);
  - tick rounding;
  - limit withdrawal;
  - attribution reconciliation;
  - the holdout lock.

## Left to the builder

- Data structures for the event loop, and how fair IV is cached per minute.
- How A's hourly SSVI fits are obtained. Read A's snapshot cache, or
  recompute with `snapshot.build` and cache in B, whichever is faster and
  exact.
- How the reference fit without the filled order's prints is computed
  (refit, or an exact leave-out on A's cached inputs).
- Figure styling.

## Design-period amendments (2026-12-19)

Made after the Task 11 bench and its diagnosis, before the design grid ran and before the preregistration, on
design-period data only (the Dec-2024 bench month; nothing from the holdout).

- **A. No reference surface past the fitted range.** A's SSVI holds theta flat past the hour's last fitted expiry,
  so sigma falls as 1/sqrt(T) there: Feb/Mar-25 expiries read about 20 vp low in 27-36% of the bench hours (median
  19.7 vp jump when the last node flips). Now the `ssvi` fair is missing (not quoted) for an expiry strictly past
  the hour fit's last fitted expiry, and the `mark` source's ssvi fallback is missing there too (`src_fair`
  "none"). Marks, valuation, greeks and the markouts' reference sigma use flat-IV extrapolation instead: the last
  fitted smile at the same standardised moneyness, sigma(k, T) = sigma_L(k sqrt(T_L / T)). Inside the range
  nothing changes; A is not edited (the wrapper is `optmm.fits.ssvi_iv`). The sizing flow (B) prices taker
  orders with the quoting fair, so orders past the fitted range leave the sizing medians: limits are sized on
  the flow the strategy can face, as with combos.
- **B. Sizing factor.** `V_ref` and `G_ref` scale by min(Q, m) / m (m = median taker size), not Q / m: a fill never
  exceeds the taker's order, so a quote size above the median cannot scale capture up. The bench Dec-2024 run
  used limits at <= 13% of V_ref (max |V_b| / V_ref 0.05 / 0.11 / 0.13, Gamma$ 0.06) and skew <= 0.13 vp (p90),
  with Q = 1 against m = 0.2 inflating V_ref and G_ref fivefold; only `pos_lim` bound.
- **C. Markouts sample.** Delta markouts stay on every fill. The leave-out theta and vol markouts are computed
  only for fills whose taker order is in a fixed 5% sample, sha256(str(oid)) mod 20 == 0 (column `lo_sampled`,
  NaN elsewhere), the same for every configuration. Leave-out refits cost about 1 s each, 6-50 h per
  configuration on all fills. In `by_bucket` the theta/vol markout sums cover the sample only (`n_lo` fills),
  so they are about 1/20 of a full-population sum; the report states per-fill means.
