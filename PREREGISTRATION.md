# Pre-registration — Deribit BTC options market making (replay simulator)

2026-12-20 (UTC). Committed before the holdout is unlocked. Everything below
was chosen on the design period only (2024-12-01 to 2025-11-30). The
numbers are copied from the committed files under `results/design/BTC/` and
`results/design/ETH/sizing.csv`. Units are USD per day unless stated. The
design spec is `docs/superpowers/specs/2026-12-19-options-mm-design.md`; where
this file and the spec differ in wording, this file states what is run.

The holdout (2025-12-01 to 2026-11-30, 365 days) is retrospective: the author
lived through it, so it is guarded, not blind. It is run once, by
`scripts/run_holdout.py`, which reads `frozen.json` (pinned by the lines of `HOLDOUT_UNLOCK`), never this
document; this document records what is frozen and why.

## 0. What the design period showed, stated first

- **All 54 grid configurations lost money over the design year.** The best
  mean daily net P&L in the grid is -3,463 (the chosen one); the worst is
  -50,714.
- The chosen configuration: mean -3,463 per day, HAC t -3.38, total
  -1.26M over 365 days. Its spread edge was large and the rest took it back:
  sum of `edge_ref` +2.38M. The largest negative terms in `attribution.csv`
  are volga -1,400,616, delta + hedge -803,312 (delta +482,674, hedge
  -1,285,986), theta + gamma -602,632 (theta +406,514, gamma -1,009,146),
  hedge basis -245,027, hedge fees -514,100 and option fees -416,225
  (vega +353,651, vanna +53,395, carry -22,574, residual -21,467, funding
  -32,674, delivery fees -20,561, slippage -5,355, settlement +420).
  **Neither secondary covers volga or delta/hedge**, so "plus short-gamma
  carry" (+1,636 per day on design) and the total (-3,463 per day) differ by
  about -5,100 per day of terms outside both secondaries.
  **"Spread capture before inventory" may be overstated:** noise in the hourly
  reference fit can inflate `edge_ref`, and the offsetting loss then lands in
  volga and the vol terms rather than in the edge.
- Selection: the highest HAC t of mean daily P&L, among configurations with
  at least 95% of the grid's maximum fill-days (365; all 54 are eligible, none
  excluded). **So the pick is the least bad of 54 losers.** The runner-up
  (kappa = 0) has t -3.40.
- Rolling-origin estimate (11 monthly origins, expanding window, 334 out-of-sample
  days, 2 distinct picks, kappa = 0 at 10 origins and the chosen one at 1):
  mean -3,163 per day, HAC t -3.07. Both numbers are reported; the 54-way
  selection and the rolling estimate are in `selection.json`,
  `rolling_summary.json`.
- Consequence: **Q1 "edge exists" on the holdout would be a surprise.** The
  pre-registered test is still run as written, and the headline is whatever it
  returns.
- The kappa difference is tiny on design: the mean of (kappa_alt - kappa0)
  is +0.95 per day (SD 1,353), because the vega limits rarely bind (the
  skew is small). Q3 is a test of a near-null effect.

## 1. Frozen set (`results/design/BTC/frozen.json`)

frozen.json sha256: 21d7207e447ba9232c6eb7ded311357ba8a1850cd1ddf70c0e00af9d37a1ff98

(The line above is the pinned hash of the committed file; the unlock script
checks it.)

Key format `BTC_{fair}_h{h}_k{kappa}_b{band}_L{L}_q{q}_ct_c0`; `ct` = crossed
sides trade as takers at the print, `c0` = combos excluded.

| Role | Key | Fair | h (vol pts) | kappa | band b |
|---|---|---|---|---|---|
| chosen | `BTC_mark_h4_k1_b2_L1_q0.5_ct_c0` | mark | 4 | 1 | 2 |
| other_source (Q2) | `BTC_ssvi_h4_k1_b2_L1_q0.5_ct_c0` | ssvi | 4 | 1 | 2 |
| kappa0 (Q3) | `BTC_mark_h4_k0_b2_L1_q0.5_ct_c0` | mark | 4 | 0 | 2 |
| kappa_alt (Q3) | = chosen | mark | 4 | 1 | 2 |

All at L = 1 s, q = 0.5, Q = 1 BTC. `kappa_alt` is the chosen kappa because it
is > 0 (the spec's rule: chosen kappa if > 0, else 1), so the Q3 pair is
chosen vs kappa0 and the chosen run is shared. The `other_source` is the best
ssvi configuration by the same grid rule. Surface construction is A's frozen
`SnapshotCfg(window_h=1, weight_cap=5.0, direction_aware=True)`.

**Sizing** (`sizing.csv`, sha256
2ca99b009c5f2a1760b308f5551473703ad40bb4b591eab4b58bfb9dde64ab4c): V_ref per
expiry bucket (<= 7 d, 7-30 d, 30-120 d) = 25,579 / 68,019 / 105,924 (vega,
USD); G_ref = 9,443,820 (USD gamma); position limit ±10 contracts per
instrument; Q = 1. Median taker size 0.2, so the sizing factor is
min(Q, m)/m = 1 (amendment B below). ETH sizing (sensitivity row only,
`results/design/ETH/sizing.csv`) sha256
6a2fa261c0fae2d26edbecbc6504e6bad8746e988a1217317a6a966e3d7f1383.

Design code: `design_code_sha256` 0cf321ef08036080bf188eeb921c49bd80b4415ff203af7a6f0fb7841e8f7fa5.
The holdout refuses any other current code.

## 2. Inference

- **Method: HAC.** Primary inference is the one-sided 95% Newey-West
  (Bartlett, 5 lags) bound on the mean daily series. Coverage check: stationary
  bootstrap (mean block 5, 2000 simulations, seed 0) of the centred design
  daily P&L at holdout length (365): the HAC bound covers 0.900, against a
  threshold of 0.90 (switch only if below). **This is exactly on the line**
  (1,800 of 2,000), so HAC stays primary; a different seed could have gone
  the other way. Because coverage is >= 0.90, HAC is retained and **no weekly
  holdout bound is computed**; the weekly MDEs and the weekly size-corrected
  critical value below are design diagnostics only. (The weekly design:
  non-overlapping 7-day means from 2025-12-01, t-test.) Coverage of the other endpoints is 0.912 (Q2
  difference), 0.954 (Q3 difference), 0.995 and 0.986 (the two Q1
  secondaries); only Q1 decides the method, and the method applies to all
  endpoints.
- **Size under skew** (iid resamples of the centred design values, 2000
  simulations, seed 0): the nominal HAC bound (critical value 1.645) has a
  false-positive rate of 0.074. The size-corrected critical value is **1.878**.
  The size-corrected bound is a labelled secondary column and does not decide.
  If Q1 says "edge exists" and the size-corrected bound is <= 0, RESULTS.md
  says so in the headline. (Weekly diagnostic: rate 0.069, critical value 1.903 versus
  nominal 1.675; `infer.size_check` uses the first 364 days, 52 x 7, not the
  folded 8-day last week.)
- **delta = 652.18 per day** = 10% of the chosen configuration's design mean
  |daily sum of `edge_ref`| (6,521.78; `delta.csv`). delta_Q3 = delta.
- **MDEs** (method-matched, 80% power, 5 lags, `power.csv`, HAC primary,
  weekly beside it):

  | Endpoint | HAC MDE | weekly MDE | Design mean |
  |---|---|---|---|
  | Q1 net P&L | 2,549.5 | 2,513.3 | -3,463 |
  | Q2 difference (ssvi - mark) | 3,984.6 | 4,467.7 | -8,342 |
  | Q3 difference (kappa_alt - kappa0) | 193.4 | 212.6 | +0.95 |
  | spread capture before inventory | 4,034.0 | 4,128.8 | +5,381 |
  | plus short-gamma carry | 1,892.4 | 1,959.3 | +1,636 |

  The Q1 MDE (2,549.5) is far above delta (652.2), so **Q1 "no evidence" is
  unreachable; the holdout can return "edge exists" or "underpowered"**. Q3's
  MDE (193.4) is below delta_Q3, so Q3's "underpowered" is unreachable.
- Days with no data are dropped (NaN) in the holdout bound, while every MDE
  above assumes all 365 days; missing days make the realised MDE larger.
- Seeds: bootstrap seed 0 throughout; Q3 bootstrap 10,000 resamples, mean
  block 5, days resampled jointly for both series.

## 3. Decision rules

**Q1 (primary; the headline).** H0: mean daily net P&L <= 0, one-sided.
"Edge exists" if the one-sided 95% HAC lower bound on the 365 holdout days is
above 0. Otherwise "no evidence" if the MDE <= delta, else "underpowered"
(delta = 0 would be "undetermined"; it is not 0). The result is reported with
its decomposition. The terminal book at 2026-11-30 is valued at the `ssvi`
reference (spec: "Q1 values the holdout's last-day book at the reference").
Liquidating it across h (longs at sigma_ref - h, shorts at sigma_ref + h) is a
labelled sensitivity row, not the headline.

**Two secondary estimates, each with a HAC CI, neither a claim:**
- "spread capture before inventory": daily sum of `edge_ref` minus option fees;
- "plus short-gamma carry, which includes the variance premium": `edge_ref`
  minus option fees, minus hedge fees and hedge slippage, plus hedge basis,
  theta and gamma.

**Q2.** Two-sided paired HAC (5 lags) 95% CI of the daily P&L difference,
**ssvi minus mark** (the ssvi and mark configurations among chosen and
other_source). An estimate with a CI; a claim only if the CI excludes 0.

**Q3.** "Skew helps" if both hold: (i) the stationary-bootstrap 95% upper
bound of SD(kappa_alt)/SD(kappa = 0) is below 1; (ii) the one-sided 95% lower
bound of mean(kappa_alt) - mean(kappa = 0) is above -delta_Q3 (= -652.18).
Otherwise "no evidence" if the difference's MDE <= delta_Q3 (the case here),
"underpowered" if not.

**Headline hierarchy.** Q1 is the headline. Q2, Q3 and the secondaries are
reported beside it and never replace it. No multiplicity adjustment across Q1-Q3.

## 4. Sensitivity and descriptive lists (none is a claim)

- Sensitivity rows (chosen configuration, each with a HAC CI and the paired
  difference to chosen): q = 0 and q = 1; L = 5 s and 60 s; combos included;
  crossed sides withdrawn instead of traded; ETH (ETH sizing, 10 ETH quote);
  terminal-book liquidation across h.
- Descriptive: edge and markouts by moneyness, tenor bucket, taker-size decile
  and hour of day; P&L attribution; shares of quotes and fills by fair source,
  underlying source, expiry bucket, unfitted-expiry fills and crossed fills;
  forward validation of the fill rule against the recorded books (complete
  days from 2026-12-19 only, descriptive with n).
- Markouts: delta at 1, 5 and 60 minutes on every fill; theta and vol at the
  first and second hourly fit, on a 5% sample (see disclosure f).

## 5. Disclosures

a. **A's holdout results were seen on 2026-12-19, before B was frozen.** They
   (the VRP and the short-straddle P&L on the same holdout year) bear on B's
   inventory-carry term, and so on Q1's total. B's holdout is therefore not
   blind with respect to the market's behaviour, and B's design choices were
   made by someone who knew how that year went for short option positions.
b. **The `iv` caveat (it does enter).** A's reference fit reads the print `iv`
   field (`snapshot.clean` drops `iv <= 0`; `costs.spread_proxy` buckets by
   `iv`). So `iv` enters: the `ssvi` quoting fair, hence `other_source` (Q2's
   ssvi side); the chosen mark configuration's ssvi fallback (18.0% of quotes,
   `counts_chosen.json` `src_fair`); the sizing flow, which is priced at
   ssvi (`select.py`); and the `ssvi` reference used for valuation and
   `edge_ref`. B's anti-goal tests cover the flow, fair and quote code paths
   only, not A's use of `iv` inside its fit.
c. **Fill-rule assumptions (named).**
   - Tick ruling: off-grid prints are all combo legs; the share among
     non-combo prints is 0%, so no non-combo print is dropped for tick reasons.
   - Crossed fills are priced at the VWAP over the through-prints (the prints
     through our quote), with the taker fee, for min(resting, printed size).
     **This departs from the spec**, which says the crossed side trades at
     "that print's price".
   - A crossed side with nothing resting lets the other side's maker fill
     proceed.
   - Limit rule: a quote side is withdrawn when a full-size fill would END past
     a limit AND move that quantity further from zero (`quote._breach`). It
     applies to the instrument position (+-10), the bucket vega (V_ref) and
     the total Gamma$ (G_ref); reducing a breach is allowed.
   - q = 0.5 at an equal price; L = 1 s.
   - The spec's optimistic and pessimistic flow assumptions (a quote strictly
     inside a print is at the front; takers a tighter quote would have
     attracted are missed) stand. On design, 15,674 of 56,168 chosen fills
     (28%) were crossed fills.
d. **Maker-fee evidence gaps.** No archived fee page exists before 2025-04-15;
   the 3 bps maker rate is carried back unconfirmed to December 2024. A's 2026
   Wayback snapshots (09-15, 10-22, 11-13, 11-29, 12-12) were not scraped for
   the maker side (the live page and `get_instrument` on 2026-12-19 show 3 bps).
   The perp taker fee changed in 2026; its effective date 2026-10-22 was chosen
   inside the unpublished window 2026-09-15..2026-10-22 (see the header of
   `~/vol-surface/configs/fees.yaml`).
e. **Design-period amendments A-C were made after seeing the December-2024
   bench P&L** (`bench_before_fix.json` against `bench.json`), on design
   data only: A, no reference surface past the fitted range; B, sizing scaled
   by min(Q, m)/m; C, the markout sample. The sizing flow also excludes orders
   past the fitted range, as it excludes combos. Effect on the four bench
   configurations (P&L before -> after; `edge_ref` before -> after, USD):
   ssvi_h2_k1_b1 -687,206 -> -661,006, 2.21M -> 1.29M; mark_h2_k1_b1
   -231,519 -> -455,127, 1.21M -> 0.52M; ssvi_h1_k3_b0.5 -1,716,957 ->
   -1,058,635, 2.78M -> 1.72M; mark_h4_k0_b2 +122,894 -> -219,516, 0.99M ->
   0.24M. `edge_ref` fell 38-76% everywhere; P&L fell for the mark
   configurations and rose for the two ssvi ones. The only positive bench
   P&L became negative. The amendments removed phantom edge; they were not
   tuned toward a positive result.
f. **Leave-out theta and vol markouts run on a deterministic 5% sample of taker
   orders** (sha256(str(oid)) mod 20 == 0). Delta markouts use all fills.
   Per-fill means are reported; raw sampled sums are never shown beside edge.
g. **The bench speed gate was missed**: 120 s per configuration-month required,
   about 190-197 s measured; accepted.
h. **Selection bias.** The 54-way selection and the rolling-origin estimate
   (section 0) are both reported; the design t is not evidence.
i. **Weekly method tail.** A tail under 7 days is folded into the last week:
   365 days are 51 weeks of 7 and one of 8.
j. **Re-reads.** After unlock, only `run_holdout.py`'s own ledger and guards
   prevent repeated reads of the holdout. It is run once and never rerun to
   change a result; any rerun is listed in RESULTS.md with its reason.
   Pointing `--out` at a fresh directory holding copies of the design files would bypass the never-rerun ledger;
   the run uses the default `results/`, and this is the only holdout run.
k. **Mark IV gap.** Mark IV is NaN for prints in [day - 2h, day - 1h) (a known
   gap in the mark source's lookback). Affected fills get no mark-based edge
   (`edge_mark` uses `n_mark` as its denominator).
l. **Reproducing `design_code_sha256`.** It was computed on the run host, where
   A's `configs/fees.yaml` is the blob from A commit 431f46a. A at 51164f8
   differs from it only in comment text (identical values, identical `.py`).
   To reproduce the hash, check out A at 51164f8 and restore
   `configs/fees.yaml` from 431f46a.
m. **Sizing departs from the spec's wording.** The spec says V_ref uses the
   "median design daily |vega| of taker flow". `select.py` takes the median over
   days of the absolute NET signed vega of the day's taker flow per bucket
   (buy and sell offset), which is smaller than a gross sum, so the limits are
   tighter than the gross reading would give. G_ref is built the same way. The
   limits rarely bind anyway (section 0), so Q3 is near-null (design mean
   difference +0.95 per day).
n. **No git on the run host.** The holdout and forward runs execute on a host
   without git; the Mac commit synced to it is recorded in RESULTS.md.

## 6. Reading guide

- On design, quoted/crossed/fair-source shares for the chosen run: 57.5% of
  orders found quoted (34% blocked by T < 2 d, 7.5% out of scope); fair from
  the mark 82%, ssvi fallback 18% at the order level; underlying from the print
  index 98%, perp fallback 2% (`counts_chosen.json`).
- The decomposition matters more than the total: spread capture is
  positive on design (+5,381 per day) and the loss comes from inventory carry,
  hedge costs and fees.
- What would change my mind: a holdout Q1 lower bound above 0 with a
  size-corrected bound above 0 and a positive "before inventory" estimate would
  say the design loss was a design-year property. A Q1 "underpowered" with a
  negative point estimate says what design already says. Nothing here is a
  claim until the CI excludes the relevant null, and the MDEs above say how
  large an effect that takes.
