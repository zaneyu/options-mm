# Options Market-Making Replay Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A tested replay simulator that quotes phantom two-sided Deribit option markets, from A's SSVI surface or from Deribit's mark, against every real taker print. It attributes P&L per fill and per day, selects one configuration on the design year, then runs the pre-registered holdout and the forward fill-rule validation.

**Architecture:** Package `optmm` (src layout) uses `volsurface` (project A) as a library.
- The pure pieces are tested on planted data: orders, quoting, fills, book, attribution, markouts and inference.
- `fits`, `market` and `runner` read A's store behind B's own lock and cache per hour and per day.
- Scripts run on remote-box; the Mac runs tests.

**Tech Stack:** Python ≥ 3.12, numpy, pandas, scipy, pyarrow, pyyaml, requests, matplotlib (`viz`), pytest, ruff, and `volsurface` as a path dependency.

**Spec:** `docs/superpowers/specs/2026-12-19-options-mm-design.md`. It is binding and wins on any conflict.

## Global Constraints

- **Tooling:** `requires-python = ">=3.12"`; pytest `filterwarnings = ["error"]`, `pythonpath = ["src"]`; ruff line-length 120, `select = ["F"]`.
- **A is a library; never edit or copy its files.** Mac: `[tool.uv.sources] volsurface = { path = "../vol-surface", editable = true }`, `uv venv -p 3.13 && uv pip install -e ".[dev,viz]"`. Box: a 3.12 `.venv`; prefix commands with `PYTHONPATH=src:$HOME/vol-surface/src VOLSURFACE_DATA=$HOME/vol-surface-data`; jobs via `rbox push|bg|log|pull`; the grid uses 4 processes, one configuration each.
- **Conventions:** UTC; T = s/(365·86400); expiry 08:00; Black-76, r = 0, coin premium = USD/F; P&L in USD at S; 1 vol point = 0.01.
- **Splits (`optmm.lock`):** design 2024-12-01 … 2025-11-30 23:59:59; holdout 2025-12-01 … 2026-11-30 23:59:59; forward from 2026-12-01; recorder from 2026-12-19. Ends are `:59` to match A's `check_access`. Terminal marks at the split end with the 23:00 fit. Unlock file `~/options-mm/HOLDOUT_UNLOCK`.
- **Frozen surface:** `FROZEN_CFG = SnapshotCfg(1, 5.0, True)`, SSVI only.
- **Primary run:** BTC, L = 1 s, q = 0.5, crossed sides trade, combos excluded, Q = Q_total = 1 BTC (10 ETH). **Grid:** fair {ssvi, mark} × h {1, 2, 4} × κ {0, 1, 3} × b {0.5, 1, 2} = 54.
- **Scope and freshness:** 2 d ≤ T ≤ 120 d; |ln(K/F)| ≤ 0.35; a non-block print in [t−L−7 d, t−L]; buckets (0, 7], (7, 30], (30, 120] d. Index print ≤ 60 s old, else perp; stale after 300 s without print or candle; marks ≤ 60 min old.
- **Limits:** |V_b| ≤ V_ref[b], |Γ$| ≤ G_ref, |position| ≤ 10Q. V_ref[b] = 5 × median design daily |net taker vega| × Q / median taker size; G_ref likewise over all buckets. Vega in USD per vol point; Γ$ = Σ qty·Γ·F·S·0.01.
- **Ticks** (`get_instrument`, 2026-12-19): 0.0001, 0.0005 above 0.005. **Fees:** option maker = taker = 0.0003, cap 12.5% of price; delivery and hedge costs as A.
- **Inference:** Newey-West 5 lags, one-sided 95%, n_holdout = 365; coverage bootstrap block 5, 2000 sims, seed 0, threshold 0.90 (else weekly means); δ = 0.10 × design mean |daily Σ edge_ref|; Q3 bootstrap 10000, block 5, seed 0.
- **Anti-goal pins:** flow, fair and quote code never read `iv`, never price an order off itself, never use data after t − L.
- **Tests and commits:** synthetic data only (`tests/synth.py`); at least one commit per task (T11 and T13 results, and T12's tables, prereg and unlock, are separate commits), no Claude or Co-Authored-By trailer; no push without the user. Web scraping and search use the local `mcp__firecrawl__*` only; reads of Deribit's public JSON API (`public/get_instrument`) are plain `curl`, as A's `deribit` module does.

## A functions used (verified at vol-surface `f0904fd`)

- `black76`: `price_coin(F, K, T, sigma, kind)`, `price_usd(...)` (vectorised, scalar `kind`); `greeks_usd(F, K, T, sigma, kind) -> dict` (delta, gamma, vega per unit σ, theta per year, vanna, volga); `implied_vol(price_coin, F, K, T, kind) -> float` (scalar, NaN on failure).
- `store` (each loader filters [start, end] inclusive, runs `periods.check_access` first, and adds `ts` only when the frame has a `timestamp` column; `load_delivery` has none, so read delivery by `date`): `load_trades(currency, start, end, outcome_end=None, kind="option")` with `timestamp`, `trade_id` (str: `"351045292"`, `"ETH-238177307"`), `instrument_name`, `direction`, `amount`, `price`, `index_price`, `mark_price`, `iv`, `block_trade_id`, `combo_id`, `expiry`, `strike`, `opt_kind`; `load_candles(instrument, start, end, outcome_end=None)` (`timestamp` = candle start); `load_delivery(...)` (`date`, `delivery_price`); `load_funding(...)` (`timestamp`, `interest_1h`).
- `periods`: `is_unlocked(root=None)`, `check_access(start, outcome_end)`, `split_of(start)`, `HoldoutLocked`.
- `snapshot`: `SnapshotCfg(window_h, weight_cap, direction_aware)`; `build(at, trades, curve, cfg, proxy, models=MODELS, perp=None) -> Snapshot` (`.fits["ssvi"]`, `.T`, `.coverage`); `curve_for(at, currency)`; `load_perp(currency, start, end) -> pd.Series`; `perp_at(perp, t_ms) -> np.ndarray`; `MIN_NODE_T`; private `_otm_iv(price, F, K, T, kind) -> (sigma, otm_kind, otm_price)`.
- `ssvi.SSVIParams.w(k, T)`; `theta` is keyed by T.
- `forward`: `curve_inputs(at, currency) -> (future_px, perp_px, parity)` (raises `ValueError`); `forward_curve(at, future_px, perp_px, parity, min_node_T=0.0)` → `curve(expiry) -> (F, source)`; `parity_forward(trades, expiry, at, window_s=60, min_pairs=3)`.
- `costs`: `spread_proxy(trades, forward)`; `option_fee_coin(amount, price_coin, date)` (taker); `delivery_fee_coin(amount, settlement_value_coin, date, expiry)`; `perp_fee_usd(notional_usd, date)`; `hedge_slippage_usd(contracts, currency, price, ticks=1)` (contracts = USD face / contract_usd); `perp_contract_usd(currency)`.
- `ledger`: `Position(coin_balance, options, perp_contracts=0.0, perp_entry=nan)`; `value_usd(pos, S, F_of, iv_of, t)`, `hedge_delta(pos, S, F_of, iv_of, t)` with `F_of(expiry, S)`, `iv_of(inst)`; `contracts_to_neutralize(delta, S)`; `trade_perp(pos, dcontracts, price, fee_usd) -> Position`; `option_usd(F, K, T, sigma, kind)`; `year_frac(expiry, t)`.
- `attribution.step(pos, S0, S1, F0, F1, iv0_K, iv1_K, dt, t0) -> dict` over `TERMS` (nine) + `"total"`.
- `stats`: `hac_t(x, lags=30)`; private `_lrv(x, lags)`.
- `download.run_day(currency, day: date, root: Path) -> dict` writes every dataset under `root/{periods.split_of(day)}/`. Store paths and `synth.write_store` use A's `periods.split_of` (four values, with a gap); B's `lock.split_of` is used only for locks and cache directories.
- `instruments.parse(name) -> Instrument(currency, expiry, strike, kind)`.
- **A's hourly recipe** (`run_design._snapshot_worker` + `day_proxy`), reproduced by `fits.build_hour`: `inp = forward.curve_inputs(H, cur)`; `curve = forward.forward_curve(H, *inp, min_node_T=snapshot.MIN_NODE_T)`; trades [H−1h, H]; perp [H−2h, H]; proxy = `costs.spread_proxy` over trades in [day−1d, day−1ms] with `snapshot.curve_for(day, cur)`, or None; `snapshot.build(H, trades, curve, FROZEN_CFG, proxy, models=("ssvi",), perp=perp)`.

## Resolved ambiguities

1. **One side once:** an order that crosses one side and reaches the other gives only the crossed fill: prints through our price, best first, up to resting, one fill at VWAP, taker fee per slice. In the withdraw row the maker fill proceeds instead. VWAP over several through-prints is a named fill-rule assumption (README and `PREREGISTRATION.md`); the spec fixes only the single-print case.
2. **Depletion:** an episode refills at its last fill + L; each fill inside it accumulates and restarts the clock.
3. **Skew and limits** use inventory known at t − L, with greeks at the quote forward and the H_q SSVI fit (both sources), refreshed per minute of t − L or on a known-inventory change. The limit test uses the full resting size.
4. **Hedging and valuation** use the `ssvi` reference for every strategy. A hedge decided at t executes at the first candle close strictly after t, sized at execution.
5. **Prints:** index and mark series use all non-block prints, combo legs included; combo and non-combo prints never merge into one order.
6. **Split edges:** the scope lookback reads backward across an edge, never forward.
7. **Missing fits:** valuation holds the last fit with params (counted); `ssvi` quoting needs the H_q fit itself.
8. **Mark IV:** inverted on the OTM leg at B's own forward at the print time.
9. **Leave-out** drops the order's prints from the window, the parity and the day proxy. With D = H.normalize(), a refit is needed at H when the order's time lies in [H−1h, H] or [D−1d, D] (closed, as A's parity windows are); otherwise the normal fit is reused.
10. **Sizing:** net signed daily taker vega per bucket, in-scope orders, at the reference and event time.
11. **δ** uses the chosen configuration's design daily Σ edge_ref.
12. **Fill-day exclusion** is relative to the grid's maximum (A's precedent); ties go to smaller h, κ, b, then ssvi.
13. **ETH** runs the BTC-chosen configuration with ETH sizing, holdout only, descriptive.
14. **Weekly fallback:** non-overlapping 7-day means from the split's first day; t-based MDE.
15. **Missed flow:** share inside × (1 − fill rate given inside), an upper bound.
16. **`iv` in A's fit:** `snapshot.clean` drops `iv ≤ 0` and `costs.spread_proxy` buckets by `iv`; the README and `PREREGISTRATION.md` say so.
17. **Bench gate:** at most 120 s per configuration-month.
18. **Forward partition:** `$OPTMM_DATA` (default `~/options-mm-data`) is an A-layout root filled by `download.run_day` from 2026-11-23 to yesterday; forward runs point `VOLSURFACE_DATA` at it.
19. **Missing event data:** no delivery price settles at the 08:00 S; no perp candle hedges at P = S; a stale underlying in valuation holds the last finite F/S per expiry (as A's straddle); all counted.
20. **Descriptive moneyness edges** in k: [-0.35, -0.15, -0.05, 0.05, 0.15, 0.35]. **Sensitivity rows:** q {0, 1}; L {5, 60} s; combos; crossed withdrawn; liquidation at σ_ref ∓ h; ETH.

## Review Focus

1. **An hour without an SSVI fit or a curve.** `ssvi` quoting pauses (`no_fair`), the reference holds the last fit, and P&L stays finite. *(RF1, Task 9)*
2. **Equal timestamps at 08:00 and at hour edges.** Settlement runs after the step that reaches 08:00 and before any step from it. An order whose t − L falls in the previous hour uses that hour's fit. *(RF2, Task 9)*
3. **A missing delivery price, perp candle or underlying.** The fallback is counted, with no crash. *(RF3, Task 9)*
4. **Deep-OTM prices.** A bid that rounds to 0 is withdrawn. A mark at or below intrinsic falls back to `ssvi`. *(RF4, Tasks 3–4)*
5. **A killed grid process or stale cache.** The run resumes identically, and a code-hash mismatch refuses. *(RF5, Task 10)*

---

## File structure

```
pyproject.toml .gitignore README.md PREREGISTRATION.md RESULTS.md .github/workflows/ci.yml
configs/{contracts,fees,grid}.yaml
src/optmm/  lock config flow fits market fair quote fill book attrib markouts sim runner select infer report books  (.py)
scripts/    unlock_holdout check_unlock_order run_design prereg_tables run_holdout run_forward make_figures  (.py)
tests/      conftest.py synth.py test_<module>.py
results/    design/{CUR}/ holdout/{CUR}/ forward/{CUR}/ cache/{split}/{CUR}/ (only `results/cache/` and `results/design/*/runs/` are gitignored; summary CSV and JSON files are committed)
```

---

### Task 1: Scaffold, configs, fee and tick check, B lock

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `README.md` (stub), `.github/workflows/ci.yml`, `configs/{contracts,fees,grid}.yaml`
- Create: `src/optmm/{__init__,lock,config}.py`, `scripts/{unlock_holdout,check_unlock_order}.py`
- Test: `tests/conftest.py`, `tests/test_lock.py`, `tests/test_config.py`

**Interfaces:**
- Consumes: `periods.HoldoutLocked`, `periods.is_unlocked`.
- Produces:
  - `lock`: `REPO_ROOT`, `UNLOCK_FILE`, `DESIGN_START`, `DESIGN_END`, `HOLDOUT_START`, `HOLDOUT_END`, `FORWARD_START`, `RECORDER_START`.
  - `class BLocked(periods.HoldoutLocked)`.
  - `lock.is_unlocked() -> bool`.
  - `lock.check(start, end) -> None`: raises unless unlocked when `start >= HOLDOUT_START` or `end > DESIGN_END`.
  - `lock.split_of(day) -> Literal["design", "holdout", "forward"]`, `lock.split_end(split, last=None) -> pd.Timestamp` (forward has no end: it needs an explicit `last` day, else `ValueError`, and returns that day's 23:59:59), `lock.days(split, last=None) -> list[pd.Timestamp]`.
  - `config`: `tick_steps(currency) -> list[tuple[float, float]]`, `Q(currency) -> float`, `bucket(T) -> int` (0 for 0 < T ≤ 7 d, 1 for ≤ 30 d, 2 for ≤ 120 d, −1 only for T ≤ 0 or T > 120 d), `T_lt_2d(T) -> bool` (T < 2 d; scope is T ≥ 2 d, closed), `grid() -> dict`, `option_maker_fee_coin(amount, price_coin, date) -> float`.
  - `config.code_sha256() -> str`, over the simulation modules (`lock config flow fits market fair quote fill book attrib sim markouts runner`), `configs`, and A's `src/volsurface` and `configs/{fees,contracts}.yaml`.
  - `config.cache_dir(root, split, currency) -> Path` = `{root}/cache/{split}/{currency}`; `root` defaults to `REPO_ROOT/results`.
  - Fixtures:
    - `b_locked` and `b_unlocked` patch `lock.REPO_ROOT`;
    - `a_locked` patches `periods.is_unlocked` to return False;
    - `store_root` sets `VOLSURFACE_DATA` to `tmp_path`; `git_repo(tmp_path, commits)` builds a temp git repo with one commit per named file.
  - Both scripts `importlib`-load A's script of the same name and call `main(B_ROOT)`.

- [ ] **Step 1: Confirm venue facts; write configs.**
  - On the box, `curl` `public/get_instrument` for a live BTC option and a live ETH option. Expect `tick_size_steps [{above_price: 0.005, tick_size: 0.0005}]` and maker = taker = 0.0003.
  - Scrape the fees page and the Wayback snapshots listed in A's `fees.yaml` with `mcp__firecrawl__firecrawl_scrape`. Record each maker regime as A records its regimes (`effective_from`, `confirmed_from`, `source_url`, `checked`).
  - Measure the share of non-block design prints above 0.005 that are off the 0.0005 grid. Record the measured share in `contracts.yaml`. If it is above 0.1%, `tick_steps` gains a `date` argument, threaded through Task 4 (`make_quote`, `round_*`), Task 5 (`match`) and Task 9 (`sim`), and `test_tick_steps` is amended in the same task; otherwise the signature stays undated.
  - `grid.yaml` holds the grid, L, q, the sensitivity rows, and the scope and freshness numbers.
- [ ] **Step 2: Write the failing tests.**

```python
def test_holdout_refused_even_if_A_unlocked(b_locked, monkeypatch):
    monkeypatch.setattr(periods, "is_unlocked", lambda root=None: True)
    with pytest.raises(BLocked): check(ts("2025-12-01"), ts("2025-12-01 01:00"))
def test_design_end_inclusive(b_locked): check(DESIGN_START, DESIGN_END)
def test_horizon_past_split_refused(b_locked):
    with pytest.raises(BLocked): check(ts("2025-11-30 23:00"), ts("2025-12-01"))
def test_unlocked_allows_forward(b_unlocked): check(ts("2026-12-19"), ts("2026-12-20"))
@pytest.mark.parametrize("d,s", [("2025-11-30", "design"), ("2025-12-01", "holdout"), ("2026-11-30", "holdout"), ("2026-12-01", "forward")])
def test_split_of(d, s): assert split_of(ts(d)) == s
def test_maker_fee_cap():
    assert option_maker_fee_coin(1.0, 0.0001, "2025-06-01") == pytest.approx(0.125 * 0.0001)
    assert option_maker_fee_coin(1.0, 0.05, "2025-06-01") == pytest.approx(0.0003)
def test_tick_steps(): assert tick_steps("BTC") == tick_steps("ETH") == [(0.0, 0.0001), (0.005, 0.0005)]
@pytest.mark.parametrize("d,b", [(0.5, 0), (7, 0), (7.5, 1), (30, 1), (120, 2), (121, -1), (0, -1)])
def test_bucket_edges(d, b): assert bucket(d / 365) == b
def test_scope_closed_at_2d(): assert T_lt_2d(1.99 / 365) and not T_lt_2d(2 / 365)
def test_forward_split_end_needs_last():
    with pytest.raises(ValueError): split_end("forward")
    assert split_end("forward", last=ts("2026-12-18")) == ts("2026-12-18 23:59:59")
def test_unlock_before_prereg_fails(tmp_path):
    repo = git_repo(tmp_path, commits=["HOLDOUT_UNLOCK", "PREREGISTRATION.md"]); assert check_unlock_order.main(repo) == 1  # unlock committed first
```

- [ ] **Step 3:** Run `pytest tests/test_lock.py tests/test_config.py -v`. Expected: FAIL (ImportError).
- [ ] **Step 4: Implement.** `.gitignore` ignores `results/cache/` and `results/design/*/runs/` only (A's precedent: cache ignored, results committed). `ci.yml` uses Python 3.13. It checks out B into `options-mm/` with `fetch-depth: 0`, and `${{ github.repository_owner }}/vol-surface` at `ref: f0904fd` into `vol-surface/` with `token: ${{ secrets.VOLSURFACE_TOKEN }}`. It then runs `uv pip install -e ".[dev]"`, ruff, pytest and `scripts/check_unlock_order.py`.
- [ ] **Step 5:** Run `pytest -q && ruff check src tests scripts`. Expected: PASS.
- [ ] **Step 6: Commit:** "Scaffold optmm: configs, fee and tick check, holdout lock".

### Task 2: Taker-order builder

**Files:** Create `src/optmm/flow.py`; Test `tests/test_flow.py`

**Interfaces:**
- Consumes: `store.load_trades`, `lock.check`.
- Produces:
  - `flow.trade_id_int(tid: str) -> int`, the trailing digits.
  - `@dataclass(frozen=True) class Orders`. Per order, sorted by (t_ms, oid):
    - `t_ms`, `oid` (the integer suffix of the smallest trade_id), `inst`, `side` (+1 taker buy), `total`, `combo`;
    - CSR prints `offsets`, `px`, `amt` and `tid` (API `trade_id` strings), best-first for the taker;
    - per instrument: `names`, `expiry`, `strike`, `kind`.
  - `flow.build_orders(trades, include_combos=False) -> Orders`. It drops blocks. The group key is (instrument, direction, timestamp, has combo_id).
  - `flow.load_trades(currency, start, end) -> pd.DataFrame`. It runs `lock.check`, then the store, then drops block rows and the `iv` column.
  - `flow.last_print(trades) -> dict[str, int]`.
  - `flow.print_times(trades) -> dict[str, np.ndarray]` (sorted per instrument) and `flow.listed(orders, print_t, prior, L_ms, lookback_ms=7*86_400_000) -> np.ndarray[bool]`: a print exists in [t−L−lookback, t−L].

- [ ] **Step 1: Write the failing tests.** Define `INST`, `prints(rows)` and `assert_orders_equal(a, b)` at the top of `tests/test_flow.py`; `prints` takes rows `(inst, direction, ts, trade_id, price, amount)` and returns a trades frame with `mark_price`, `iv`, `block_trade_id` and `combo_id` columns.

```python
def test_same_ms_same_side_is_one_order():
    o = build_orders(prints([(INST, "buy", 5, "11", 0.011, 2.0), (INST, "buy", 5, "10", 0.010, 1.0)]))
    assert len(o.t_ms) == 1 and o.total[0] == 3.0 and o.oid[0] == 10 and list(o.px) == [0.010, 0.011]
def test_opposite_sides_same_ms_two_orders():
    o = build_orders(prints([(INST, "buy", 5, "11", 0.011, 1.0), (INST, "sell", 5, "12", 0.010, 2.0)])); assert list(o.side) == [1, -1] and list(o.total) == [1.0, 2.0]
def test_sort_by_int_suffix():  # same ms: "ETH-999" before "ETH-1000"
    o = build_orders(prints([(INST, "buy", 5, "ETH-1000", 0.01, 1.0), (INST, "sell", 5, "ETH-999", 0.02, 1.0)])); assert list(o.oid) == [999, 1000]
def test_blocks_dropped_combos_split():  # combos absent by default; include_combos -> flagged, never merged
    df = prints([(INST, "buy", 5, str(i), 0.01, 1.0) for i in (1, 2, 3)]).assign(block_trade_id=[None, None, "B"], combo_id=[None, "C", None])
    assert len(build_orders(df).t_ms) == 1 and list(build_orders(df, include_combos=True).combo) == [False, True]
def test_never_reads_iv_or_mark(): assert_orders_equal(build_orders(df), build_orders(df.drop(columns=["iv", "mark_price"])))
def test_first_ever_print_not_listed():
    o = build_orders(prints([(INST, "buy", 5_000, "1", 0.01, 1.0)])); assert not listed(o, {INST: np.array([5_000])}, {}, 1000)[0]
def test_load_locks_before_store(b_locked, monkeypatch):
    monkeypatch.setattr(store, "load_trades", lambda *a, **k: pytest.fail("store read"))
    with pytest.raises(BLocked): load_trades("BTC", ts("2025-12-02"), ts("2025-12-03"))
```

- [ ] **Step 2:** Run `pytest tests/test_flow.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement `flow.py`.** Use a `groupby` on the key, then `np.lexsort` for the CSR arrays.
- [ ] **Step 4:** Run `pytest tests/test_flow.py -v`. Expected: PASS.
- [ ] **Step 5: Commit:** "Taker-order builder and scope listing".

### Task 3: Underlying, hourly reference fits, fair-value sources

**Files:**
- Create: `src/optmm/{fits,market,fair}.py`, `tests/synth.py`
- Test: `tests/test_fits.py`, `tests/test_market.py`, `tests/test_fair.py`

**Interfaces:**
- Consumes: A's hourly recipe, `snapshot.perp_at`, `snapshot._otm_iv`, `SSVIParams.w`, `store.load_candles`, `store.load_delivery`, `store.load_funding`, and Tasks 1–2.
- Produces:
  - `synth.PLANTED = SSVIParams({0.01: 0.0036, 1.0: 0.36}, -0.3, 0.4, 0.5)`.
  - `synth.write_store(root, currency, start, end, seed=0) -> dict`. It writes A-layout trades (paths by A's `periods.split_of`) priced off `PLANTED`, with index and mark prices and some block and combo rows, plus perp, USDC and future candles, delivery and funding.
  - Test helpers: `planted_dm(idx_age_ms, perp_age_ms) -> (dm, t_q_ms, ref)` (`ref` has `E`, `F_H`, `idx`, `basis`, `perp_t`, `perp_H`), `with_wild_data(dm, mb, orders, L_ms)`, `mark_case(age_min, mark_coin=None, itm_call=False) -> (orders, dm, mb)`, `planted_sigma(orders, i)`, `delete_trades(root, currency, ids)`, `fills_df(**cols)`, `random_books(n, seed, dts)` and `ledger_value_args(book, mk)`. Any other helper a test calls is defined at the top of that test's file.
  - `fits.FROZEN_CFG`.
  - `@dataclass class HourFit(at, params: SSVIParams | None, T: dict, curve_inputs: tuple | None, basis_index: float)`; `basis_index` is the index price of the last print ≤ `at`.
  - `fits.build_hour(currency, H, exclude_ids=frozenset()) -> HourFit`: `lock.check(H − 1 day, H)` first; reads `store.load_trades` directly (A's recipe uses `iv`, `mark_price`); `exclude_ids` (API `trade_id` strings) leave the window, the parity (recomputed with `parity_forward`) and the day proxy. Call A's `parity_forward`, `spread_proxy` and `snapshot.build` directly, so only the futures and per-expiry parity loop of `forward.curve_inputs` is re-implemented.
  - `fits.hour_fit(currency, H, cache) -> HourFit`: pickle at `{cache}/fits/{H:%Y%m%dT%H}.pkl`, lock-checked before the read. `fits.curve(fit) -> Callable`.
  - `fits.ssvi_iv(fit, expiry, K) -> np.ndarray`: k = ln(K/F_H(e)), T_H = year_frac(e, H), σ = sqrt(w/T_H); NaN without params or at T_H ≤ 0.
  - `@dataclass class DayMarket(currency, day, idx_t, idx_px, perp, usdc, fits)`: non-block index prints from day − 2h; closes keyed by candle start; fits from the previous 23:00 to the next 00:00 (23:00 if terminal).
  - `market.load_day(currency, day, cache, terminal=False) -> DayMarket`.
  - `market.fit_for(dm, t_ms, strict) -> HourFit | None`: `floor_hour(t)`; non-strict walks back to the last fit with params.
  - `market.fwd_at(dm, t_ms, expiries) -> tuple[np.ndarray, str]`, H = floor_hour(t): `"index"` = `F_H(e)·idx(≤t)/basis_index`; `"perp"` (print > 60 s old) = `F_H(e)·perp_at(t)/perp_at(H)`; `"stale"` = NaN.
  - `market.spot_at(dm, t_ms) -> float`: latest index print, else USDC close.
  - `fair.mark_book(trades, dm) -> MarkBook`: per-instrument `t_ms`, `sigma`, the mark inverted by `_otm_iv` at `fwd_at(t_print)`; fed the non-block prints from day − 2h, as `idx`.
  - `@dataclass class QuoteInputs`, per-order arrays `t_q`, `F`, `T`, `k`, `sigma`, `bucket` (`config.bucket`), `fitted`, `in_scope` (not `config.T_lt_2d(T)`, `|k| ≤ 0.35` and `listed`), `src_fair` ∈ {ssvi, mark, mark_fallback, none}, `src_und`.
  - `fair.quote_inputs(orders, dm, mb, source, L_ms, listed) -> QuoteInputs`: vectorised, data ≤ t − L only.

- [ ] **Step 1: Write the failing tests.**

```python
def test_build_hour_equals_A_worker(store_root, tmp_path):  # rd = importlib-loaded ~/vol-surface/scripts/run_design.py
    rd._snapshot_worker(("BTC", H, FROZEN_CFG, tmp_path))
    a = pickle.loads((tmp_path / "hourly_w1_c5_da" / f"{H:%Y%m%dT%H}.pkl").read_bytes())
    b = build_hour("BTC", H)
    assert b.params == a["snap"].fits["ssvi"] and b.T == a["snap"].T and b.curve_inputs == a["curve_inputs"]
def test_leave_out_equals_deleted_rows(store_root):
    ids = frozenset(store_trade_ids("BTC", H)[:3]); a = build_hour("BTC", H, ids); synth.delete_trades(store_root, "BTC", ids)
    b = build_hour("BTC", H); assert a.params == b.params and a.T == b.T and a.curve_inputs == b.curve_inputs
def test_ssvi_iv_sticky_strike(): assert ssvi_iv(fit, e, K) == approx(np.sqrt(fit.params.w(np.log(K / F_H), T_H) / T_H))
def test_fwd_index_basis():  # "index"
    dm, t, r = planted_dm(30_000, 30_000); F, src = fwd_at(dm, t, [r.E]); assert src == "index" and F[0] == approx(r.F_H * r.idx / r.basis)
def test_fwd_perp_after_60s():  # "perp"
    dm, t, r = planted_dm(90_000, 30_000); F, src = fwd_at(dm, t, [r.E]); assert src == "perp" and F[0] == approx(r.F_H * r.perp_t / r.perp_H)
def test_fwd_stale_after_300s():  # NaN, "stale"
    dm, t, r = planted_dm(400_000, 400_000); F, src = fwd_at(dm, t, [r.E]); assert src == "stale" and np.isnan(F[0])
def test_quote_inputs_ignore_after_t_minus_L():  # wild prints and candles in (t-L, t] change nothing
    a = quote_inputs(o, dm, mb, "ssvi", 1000, lst); b = quote_inputs(o, *with_wild_data(dm, mb, o, 1000), "ssvi", 1000, lst)
    assert np.array_equal(a.F, b.F, equal_nan=True) and np.array_equal(a.sigma, b.sigma, equal_nan=True)
def test_old_mark_falls_back():  # 61 min -> "mark_fallback", sigma == ssvi
    o, dm, mb = mark_case(age_min=61); qi = lambda s: quote_inputs(o, dm, mb, s, 1000, np.ones(len(o.t_ms), bool))
    assert qi("mark").src_fair[0] == "mark_fallback" and qi("mark").sigma[0] == approx(qi("ssvi").sigma[0])
def test_mark_below_intrinsic_falls_back():  # (RF4)
    o, dm, mb = mark_case(age_min=5, mark_coin=0.0); qi = lambda s: quote_inputs(o, dm, mb, s, 1000, np.ones(len(o.t_ms), bool))
    assert qi("mark").src_fair[0] == "mark_fallback" and qi("mark").sigma[0] == approx(qi("ssvi").sigma[0])
def test_mark_iv_otm_leg():  # ITM call's mark recovers PLANTED sigma at K, 1e-8
    o, dm, mb = mark_case(age_min=5, itm_call=True); assert mb.sigma[o.inst[0]][-1] == approx(planted_sigma(o, 0), abs=1e-8)
def test_hour_fit_locked(b_locked, tmp_path):
    with pytest.raises(BLocked): hour_fit("BTC", ts("2025-12-01 01:00"), tmp_path)
```

- [ ] **Step 2:** Run `pytest tests/test_fits.py tests/test_market.py tests/test_fair.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement the three modules and `synth.write_store`.**
- [ ] **Step 4:** Run the same command. Expected: PASS.
- [ ] **Step 5: Box check.** Build the 24 hours of 2025-03-03 and compare them with A's cache in `~/vol-surface/results/design/cache/BTC/hourly_w1_c5_da/`. Expected: equal `params` and `T`.
- [ ] **Step 6: Commit:** "Underlying, hourly SSVI reference fits and fair-value sources".

### Task 4: Quoting rule

**Files:** Create `src/optmm/quote.py`; Test `tests/test_quote.py`

**Interfaces:**
- Consumes: `black76.price_coin`, `black76.greeks_usd`, `config.tick_steps`.
- Produces:
  - `@dataclass(frozen=True) class QuoteCfg(h, kappa, Q, V_ref: tuple[float, float, float], G_ref, pos_lim)`, with h and κ in vol points.
  - `quote.bucket`, a re-export of `config.bucket` (0 for 0 < T ≤ 7 d, 1 for ≤ 30 d, 2 for ≤ 120 d, −1 only for T ≤ 0 or T > 120 d); the 2 d scope is the separate predicate `config.T_lt_2d`.
  - `quote.round_bid(p, steps)` and `quote.round_ask(p, steps)`. They use integer 1e-4 units with a 1e-9 guard.
  - `Quote = NamedTuple(bid, ask, bid_iv, ask_iv, skew)`. A withdrawn side is NaN.
  - `quote.make_quote(F, K, T, kind, sigma, V_b, cfg, steps) -> Quote`.
    - s = clip(κ·V_b/V_ref[b], −h, h).
    - The bid is withdrawn if its IV or rounded price is ≤ 0.
    - After rounding, ask ≥ bid + tick(bid).
  - `quote.unit_greeks(F, K, T, sigma, kind, S) -> tuple[float, float]` returns (vega USD per vol point, Γ$) per coin.
  - `quote.side_allowed(our_side, size, vega1, gamma1, V_b, G, pos, cfg, b) -> bool`.

- [ ] **Step 1: Write the failing tests.**

```python
def test_symmetric_without_skew(): q = make_quote(*X, sigma=0.6, V_b=0, cfg=cfg(h=2, kappa=1), steps=S); assert (q.bid_iv, q.ask_iv) == approx((0.58, 0.62))
def test_long_vega_shades_down(): assert make_quote(*X, 0.6, V_REF / 2, cfg(h=2, kappa=1), S).skew == approx(0.5)
def test_skew_capped(): q = make_quote(*X, 0.6, V_REF, cfg(h=2, kappa=3), S); assert (q.bid_iv, q.ask_iv) == approx((0.56, 0.60))
@pytest.mark.parametrize("p,b,a", [(0.00123, 0.0012, 0.0013), (0.00537, 0.005, 0.0055), (0.0049, 0.0049, 0.0049), (0.0123, 0.012, 0.0125)])
def test_ticks(p, b, a): assert (round_bid(p, S), round_ask(p, S)) == approx((b, a))
def test_one_tick_apart():  # both round to the same price -> ask == bid + 0.0001
    q = make_quote(*X, sigma=0.6, V_b=0, cfg=cfg(h=0.0, kappa=0), steps=S); assert q.ask == approx(q.bid + 0.0001)
def test_bid_withdrawn_at_zero():  # (RF4) X_DEEP: ~0.00002 coin, so the bid rounds to 0
    q = make_quote(*X_DEEP, sigma=0.2, V_b=0, cfg=cfg(h=1, kappa=0), steps=S); assert np.isnan(q.bid) and q.ask == approx(0.0001)
@pytest.mark.parametrize("limit", ["vega", "gamma", "position"])
def test_limit_withdraws_breaching_side_only(limit):  # at_limit: book already at +limit, so buying breaches and selling reduces
    args = at_limit(limit); assert not side_allowed(+1, *args) and side_allowed(-1, *args)
```

- [ ] **Step 2:** Run `pytest tests/test_quote.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement `quote.py`.**
- [ ] **Step 4:** Run `pytest tests/test_quote.py -v`. Expected: PASS.
- [ ] **Step 5: Commit:** "Vol-space quoting rule: skew, ticks, limits".

### Task 5: Fill engine

**Files:** Create `src/optmm/fill.py`; Test `tests/test_fill.py`

**Interfaces:**
- Consumes: `quote.Quote`, `config.option_maker_fee_coin`, `costs.option_fee_coin`.
- Produces:
  - `fill.maker_qty(taker_side, px, amt, our_px, resting, q) -> float`. For a taker buy it is 0 if a > max(px), else `min(resting, max(0, Σamt − Σ_{p<a} − (1−q)·Σ_{p=a}))`. Taker sells are mirrored.
  - `fill.crossed_slices(taker_side, px, amt, our_opp_px, resting) -> list[tuple[float, float]]`.
  - `@dataclass class Fill(t_ms, oid, inst, our_side, qty, price, kind, fee_coin, tids)`.
  - `fill.Depletion`, with `.remaining(inst, side, t_ms, Q)` and `.record(inst, side, qty, t_ms, L_ms)`; the side refills at the last record's `t_ms + L_ms`.
  - `fill.match(t_ms, oid, inst, taker_side, px, amt, tids, quote, rest_bid, rest_ask, q, crossed, date) -> Fill | None`.

- [ ] **Step 1: Write the failing tests.** In these tests `B = ([0.010, 0.012], [1.0, 2.0])` are taker-buy prints.

```python
def test_inside_after_better_prices(): assert maker_qty(+1, *B, 0.011, 5, .5) == 2.0
@pytest.mark.parametrize("q,exp", [(0.0, 0.0), (0.5, 1.0), (1.0, 2.0)])
def test_equal_price_queue_share(q, exp): assert maker_qty(+1, *B, 0.012, 5, q) == exp
def test_outside(): assert maker_qty(+1, *B, 0.013, 5, .5) == 0
def test_sell_mirrored(): assert maker_qty(-1, [0.012, 0.010], [1.0, 2.0], 0.011, 5, .5) == 2.0
def test_resting_caps(): assert maker_qty(+1, *B, 0.009, 0.4, .5) == 0.4
def test_crossed_first_one_side_once():
    f = match(T0, 1, 0, +1, [0.008, 0.012], [1, 1], ("a",), Quote(0.009, 0.011, ...), 1, 1, .5, "trade", D)
    assert (f.kind, f.our_side, f.qty, f.price) == ("crossed", +1, 1.0, 0.008) and f.fee_coin == costs.option_fee_coin(1.0, 0.008, D)
def test_withdraw_mode_fills_ask():  # same order, "withdraw" -> maker sell 1.0 at 0.011, maker fee
    f = match(T0, 1, 0, +1, [0.008, 0.012], [1, 1], ("a",), Quote(0.009, 0.011, 0.5, 0.6, 0.0), 1, 1, .5, "withdraw", D)
    assert (f.kind, f.our_side, f.qty, f.price) == ("maker", -1, 1.0, 0.011) and f.fee_coin == approx(option_maker_fee_coin(1.0, 0.011, D))
def test_depletion_until_fill_plus_L():
    d.record(0, -1, 0.6, T0, 1000); assert d.remaining(0, -1, T0 + 999, 1.0) == approx(0.4) and d.remaining(0, -1, T0 + 1000, 1.0) == 1.0
def test_depletion_two_fills_refill_at_last_plus_L():
    d = Depletion(); d.record(0, -1, 0.6, T0, 1000); d.record(0, -1, 0.3, T0 + 500, 1000)
    assert d.remaining(0, -1, T0 + 1000, 1.0) == approx(0.1) and d.remaining(0, -1, T0 + 1499, 1.0) == approx(0.1) and d.remaining(0, -1, T0 + 1500, 1.0) == 1.0
```

- [ ] **Step 2:** Run `pytest tests/test_fill.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement `fill.py`.**
- [ ] **Step 4:** Run `pytest tests/test_fill.py -v`. Expected: PASS.
- [ ] **Step 5: Commit:** "Fill engine: trade-through rule, crossed quotes, depletion".

### Task 6: Book and hedger

**Files:** Create `src/optmm/book.py`; Test `tests/test_book.py`

**Interfaces:**
- Consumes: `ledger.Position`, `ledger.hedge_delta` (in tests), `ledger.contracts_to_neutralize`, `costs.perp_fee_usd`, `costs.hedge_slippage_usd`, `costs.perp_contract_usd`, `black76.greeks_usd`, `quote.bucket`.
- Produces:
  - `@dataclass(frozen=True) class Mark(t_ms, S, F, sigma, T)`. The arrays align with the book's instrument indices.
  - `class Book`: fields `names`, `expiry`, `strike`, `kind`, `qty`, `coin_balance = 0.0`, `perp_contracts = 0.0`, `perp_entry = nan`; methods `index(name, expiry, strike, kind) -> int`, `add_option(i, qty, coin_delta, t_ms)`, `known_qty(t_ms, L_ms) -> np.ndarray`, `position() -> ledger.Position`.
  - `book.delta_coin(book, mk) -> float`.
  - `book.risk(qty, mk) -> tuple[np.ndarray, float]` returns (vega per bucket, Γ$).
  - `class Hedger(band, Q_total, currency)`: `check(t_ms, delta)` sets `due_ms` to the first candle close strictly after t when |δ| > band·Q_total; `size(delta, S) -> float` (whole contracts); `cost(dc, P, t) -> (fee_usd, slip_usd)`.
  - `@dataclass class HedgeExec(t_ms, dc, P, S, fee_usd, slip_usd, perp_missing)`.

- [ ] **Step 1: Write the failing tests.**

```python
def test_delta_matches_ledger():  # 20 random options + perp
    for book, mk, _ in random_books(n=20, seed=0, dts=("1h",)): assert delta_coin(book, mk) == approx(ledger.hedge_delta(book.position(), *ledger_value_args(book, mk)), abs=1e-12)
def test_known_qty_lags_L():
    b = Book(names=[INST], expiry=[E], strike=[K], kind=["call"]); b.add_option(0, 2.0, 0.0, T0)
    assert b.known_qty(T0 + 999, 1000)[0] == 0 and b.known_qty(T0 + 1000, 1000)[0] == 2.0
def test_next_candle_close():
    h = Hedger(1.0, 1.0, "BTC"); h.check(ms("00:10:30.5"), 1.2); assert h.due_ms == ms("00:11:00")
    h = Hedger(1.0, 1.0, "BTC"); h.check(ms("00:11:00"), 1.2); assert h.due_ms == ms("00:12:00")
    h = Hedger(1.0, 1.0, "BTC"); h.check(ms("00:11:00"), 0.9); assert h.due_ms is None
def test_size_whole_contracts(): assert Hedger(1, 1, "BTC").size(0.33, 100_000.0) == -33_000.0
def test_costs_as_A():  # fee == costs.perp_fee_usd(dc, t); slip == costs.hedge_slippage_usd(dc / 10, "BTC", P, 1)
    dc, P, t = -33_000.0, 100_000.0, D; fee, slip = Hedger(1, 1, "BTC").cost(dc, P, t)
    assert fee == approx(costs.perp_fee_usd(dc, t)) and slip == approx(costs.hedge_slippage_usd(dc / 10, "BTC", P, 1))
def test_risk_bucket():  # T = 10 d -> vega in bucket 1 only
    vega, gamma = risk(np.array([1.0]), mk_at(T_days=10)); assert vega[0] == 0 and vega[2] == 0 and vega[1] != 0
```

- [ ] **Step 2:** Run `pytest tests/test_book.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement `book.py`.**
- [ ] **Step 4:** Run `pytest tests/test_book.py -v`. Expected: PASS.
- [ ] **Step 5: Commit:** "Option book, Greek risk and delta hedger".

### Task 7: Valuation, vectorised attribution, identity

**Files:** Create `src/optmm/attrib.py`; Test `tests/test_attrib.py`

**Interfaces:**
- Consumes: `attribution.step`, `attribution.TERMS`, `ledger.value_usd`, `ledger.option_usd`, `ledger.trade_perp`, `costs.delivery_fee_coin`, and Tasks 5–6.
- Produces:
  - `attrib.value(book, mk) -> float`.
  - `attrib.step_vec(book, mk0, mk1) -> dict` over `TERMS` + `"total"`. It raises `ValueError` if a held position has T0 ≤ 0.
  - `attrib.DAILY_COLS`: `day`, `pnl`, `edge_ref`, the nine terms, `settlement`, `basis`, `fee_option`, `fee_hedge`, `slip_hedge`, `fee_delivery`, `funding`, `n_fills`, `n_maker`, `n_crossed`, `n_hedges`, and the end-of-day `vega_b0`, `vega_b1`, `vega_b2` and `gamma_usd`. Costs are positive.
  - `class Accountant(book, mk)`; each method first steps from the last mark: `fill(f, mk, fair_ref_coin) -> float` (`edge_ref = our_side·qty·(fair − price)·S`, plus fee); `hedge(ex, mk)` (`basis = dc·(S/P − 1)`, costs `(fee+slip)·S/P`); `settle(expiry, D, mk) -> float` (coin `max(±(D−K), 0)/D`; settlement = ΔV + fee·S); `advance(mk1)`; `close_day(mk, funding_usd) -> dict` (pnl = V_end − V_start); `liquidation_adj(mk, h) -> float`.

- [ ] **Step 1: Write the failing tests.**

```python
def test_step_vec_matches_step():
    for book, mk0, mk1 in random_books(n=200, seed=0, dts=("1s", "37min", "1h", "to_expiry")):  # to_expiry: t1 = an expiry
        a, b = step_vec(book, mk0, mk1), attribution.step(book.position(), *ledger_args(book, mk0, mk1))
        assert all(abs(a[k] - b[k]) < 1e-9 for k in (*TERMS, "total"))
def test_value_matches_ledger():
    for book, mk0, _ in random_books(n=20, seed=1, dts=("1h",)): assert value(book, mk0) == approx(ledger.value_usd(book.position(), *ledger_value_args(book, mk0)), abs=1e-9)
def test_identity_planted_day():  # call expiring 08:00 + short puts; fills 00:10, 00:40; hedge 00:41 at P = 1.001 S; settle with D != F
    r = planted_identity_row()
    parts = r["edge_ref"] + sum(r[k] for k in TERMS) + r["settlement"] + r["basis"] - r["fee_option"] - r["fee_hedge"] - r["slip_hedge"] - r["fee_delivery"]
    assert abs(r["pnl"] - parts) < 1e-9 and abs(r["pnl"] - (V_END - V_START)) < 1e-9
def test_hedge_basis():  # basis == dc * (S / P - 1)
    acc, mk = planted_accountant(); acc.hedge(HedgeExec(T1, 33_000.0, 1.001 * S, S, 0.0, 0.0, False), mk)
    assert acc.close_day(mk, 0.0)["basis"] == approx(33_000.0 * (S / (1.001 * S) - 1))
def test_unsettled_expiry_raises():
    with pytest.raises(ValueError): step_vec(*expired_book())  # held position with T0 <= 0
def test_liquidation_adj_negative():  # selling longs at sigma - h and buying shorts at sigma + h only costs
    acc, mk = planted_accountant(); assert acc.liquidation_adj(mk, 2.0) < 0 and acc.liquidation_adj(mk, 0.0) == approx(0.0)
```

- [ ] **Step 2:** Run `pytest tests/test_attrib.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement `attrib.py`.** `step_vec` follows `attribution.step` term by term on arrays, with the residual computed directly. Values at T1 ≤ 0 use the intrinsic through `np.where`, never `black76` at T = 0, and positions with T1 ≤ 0 take `mk1.sigma = mk0.sigma` (ds = 0, as A's straddle at expiry); `ledger_args` in the test does the same.
- [ ] **Step 4:** Run `pytest tests/test_attrib.py -v`. Expected: PASS.
- [ ] **Step 5: Commit:** "Vectorised attribution and the daily P&L identity".

### Task 8: Markouts and leave-out refits

**Files:** Create `src/optmm/markouts.py`; Test `tests/test_markouts.py`

**Interfaces:**
- Consumes: `fits.build_hour`, `fits.hour_fit`, `fits.ssvi_iv`, `market.load_day`, `market.fwd_at`, `market.spot_at`, `ledger.option_usd`.
- Produces:
  - `markouts.delta(fills, F_at, end_ms, horizons=(1, 5, 60)) -> pd.DataFrame`. `mo_d{h}` = `our_side·qty·Δ_ref·(F(t+h) − F(t))·S/F`. `Fill.qty` is unsigned, so every markout uses the signed `our_side·qty`. It is NaN past `end_ms`.
  - `markouts.theta_vol(fills, fit_at, end_H) -> pd.DataFrame`. With H_j = floor_hour(t) + j hours, at F_t:
    - `mo_th{j}` = `our_side·qty·(C(T_Hj, σ_t) − C(T_t, σ_t))·S/F`;
    - `mo_vol{j}` = `our_side·qty·(C(T_Hj, σ^LO_Hj) − C(T_Hj, σ_t))·S/F`.
  - `markouts.leaveout_fit(currency, H, oid, tids, t_ms, cache) -> HourFit`. It caches at `{cache}/leaveout/{H:%Y%m%dT%H}_{oid}.pkl`. Unless `t_ms` lies in [H−1h, H] or [D−1d, D] (D = H.normalize()), it returns `hour_fit`.
  - `markouts.compute(fills, currency, cache, split, leaveout) -> pd.DataFrame`, with a `truncated` count.

- [ ] **Step 1: Write the failing tests.**

```python
def test_delta_markout_sign():  # long call, delta 0.5, F +1% in 5 min -> mo_d5 == 0.5 * 0.01 * S; our sell flips the sign
    F_at = lambda t: F0 * (1.01 if t > T0 else 1.0); end = T0 + 3_600_000; f = lambda s: fills_df(t_ms=[T0], our_side=[s], qty=[1.0], delta_ref=[0.5], S=[S0], F=[F0])
    assert delta(f(+1), F_at, end)["mo_d5"][0] == approx(0.5 * 0.01 * S0) and delta(f(-1), F_at, end)["mo_d5"][0] == approx(-0.5 * 0.01 * S0)
def test_truncated_at_split_end(store_root, tmp_path):  # fill 23:30, terminal day -> mo_d60 NaN, counted
    m = compute(fill_at("2025-11-30 23:30"), "BTC", tmp_path, "design", leaveout=False)
    assert np.isnan(m["mo_d60"][0]) and not np.isnan(m["mo_d5"][0]) and m.attrs["truncated"] == 1
def test_theta_constant_sigma():  # our long call decays at constant sigma
    f, fit_at, T_t, T_H1, sig = theta_case(); m = theta_vol(f, fit_at, end_H=T_END)
    assert m["mo_th1"][0] == approx((option_usd(F0, K0, T_H1, sig, "call") - option_usd(F0, K0, T_t, sig, "call")) * S0 / F0) and m["mo_th1"][0] < 0
def test_vol_uses_leave_out(store_root, tmp_path):  # an off-surface order moves H1; mo_vol1 uses the fit without it
    fit_lo = leaveout_fit(*OFF_ARGS, tmp_path); assert fit_lo.params != hour_fit("BTC", H1, tmp_path).params
    assert compute(F_OFF, "BTC", tmp_path, "design", leaveout=True)["mo_vol1"][0] == approx(vol_mo(F_OFF, fit_lo))
def test_h2_reuses_normal_fit(store_root, tmp_path):  # fill 10:30: H2 = 12:00 is hour_fit, no file written
    fit = leaveout_fit("BTC", ts("2025-03-03 12:00"), OID, TIDS, ms("2025-03-03 10:30"), tmp_path)
    assert fit.params == hour_fit("BTC", ts("2025-03-03 12:00"), tmp_path).params and not (tmp_path / "leaveout").exists()
def test_late_fill_refits_next_day(store_root, tmp_path):  # fill 23:30: H1 and H2 (next day, via proxy) are refits
    for H in ("2025-03-04 00:00", "2025-03-04 01:00"): leaveout_fit("BTC", ts(H), OID, TIDS, ms("2025-03-03 23:30"), tmp_path)
    assert sorted(p.name for p in (tmp_path / "leaveout").glob("*.pkl")) == [f"20250304T00_{OID}.pkl", f"20250304T01_{OID}.pkl"]
def test_fill_on_the_hour_refits_next_hour(store_root, tmp_path):  # fill at 10:00:00.000 -> 11:00 refit (closed parity window)
    leaveout_fit("BTC", ts("2025-03-03 11:00"), OID, TIDS, ms("2025-03-03 10:00:00.000"), tmp_path); assert (tmp_path / "leaveout" / f"20250303T11_{OID}.pkl").exists()
```

- [ ] **Step 2:** Run `pytest tests/test_markouts.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement `markouts.py`.**
- [ ] **Step 4:** Run `pytest tests/test_markouts.py -v`. Expected: PASS.
- [ ] **Step 5: Commit:** "Markouts with leave-out reference refits".

### Task 9: Event loop

**Files:** Create `src/optmm/sim.py`; Modify `tests/synth.py` (add `planted_day(**variant)`); Test `tests/test_sim.py`

**Interfaces:**
- Consumes: Tasks 2–7.
- Produces:
  - `@dataclass(frozen=True) class SimCfg(fair, h, kappa, band, L_s=1.0, q=0.5, crossed="trade", combos=False, currency="BTC")`. Its `.key` is `{currency}_{fair}_h{h}_k{κ}_b{b}_L{L}_q{q}_{ct|cw}_{c0|c1}`, e.g. `BTC_ssvi_h2_k1_b1_L1_q0.5_ct_c0`.
  - `@dataclass class DayInputs(orders, dm, mb, print_t: dict[str, np.ndarray], prior_last, delivery (by `date`), funding)`; `sim` calls `flow.listed` per run with its own L.
  - `sim.new_state(cfg, qcfg) -> State`, where `State` holds the book, hedger, depletion and accountant.
  - `sim.run_day(day, inp, cfg, qcfg, state, terminal=False, probe_ms=None) -> tuple[State, DayResult]`.
  - `DayResult`: `daily` (`DAILY_COLS`); `fills` (the `Fill` fields plus `expiry`, `strike`, `kind`, `bucket`, `k`, `S`, `F`, `T`, `sigma_ref`, `fair_ref`, `fair_own`, `fair_mark`, `edge_ref`, `delta_ref`, `vega_ref`, `taker_total`, `fitted`, `src_fair`, `src_und`); `hedges`; `counts` (source shares; `not_quoted` by {no_fair, stale, T_lt_2d, out_of_scope, not_listed, limit}; crossed and unfitted by bucket; `stale_ref_hours`, `stale_und_marks`, `no_delivery`, `perp_missing`); `probes` (ts, instrument_name, bid, ask).
  - **Order at equal times:** step → settle (08:00) → due hedge → orders by (t, oid) → minute check. Accounting steps fall at fills, hedges, hour edges, 08:00 and the day end.

- [ ] **Step 1: Write the failing tests** on `planted_day`. Tests call `run_planted(cfg=CFG, **variant) -> DayResult`, defined at the top of `tests/test_sim.py` as `run_day` on `planted_day(**variant)`.

```python
def test_all_outside_flat():  # pnl == 0, n_fills == 0
    r = run_planted(outside=True); assert r.daily["pnl"].iloc[0] == 0 and r.daily["n_fills"].iloc[0] == 0
def test_identity_on_sim_day():  # Task 7 identity, 1e-9
    d = run_planted().daily.iloc[0]; assert abs(d["pnl"] - (d["edge_ref"] + sum(d[k] for k in TERMS) + d["settlement"] + d["basis"] - d["fee_option"] - d["fee_hedge"] - d["slip_hedge"] - d["fee_delivery"])) < 1e-9
def test_skew_uses_known_inventory():  # kappa 1: order 0.5 s after a fill unskewed, 1.5 s after skewed (L = 1 s)
    p0, p1 = (run_planted(c, orders="fill_then_two").fills.price.tolist() for c in (CFG_K0, CFG_K1)); assert p1[1] == p0[1] and p1[2] != p0[2]
def test_own_order_never_its_fair():  # perturb the filled order's index and mark -> same fill
    a, b = (run_planted(own_perturbed=p).fills.iloc[:1][["price", "qty", "our_side"]] for p in (False, True)); assert a.equals(b)
def test_hour_without_fit():  # (RF1) counted no_fair; reference holds; pnl finite
    r = run_planted(drop_fit_hour=10); assert r.counts["not_quoted"]["no_fair"] > 0 and r.counts["stale_ref_hours"] > 0 and np.isfinite(r.daily["pnl"].iloc[0])
def test_order_at_0800_settles_first():  # (RF2) no ValueError; settlement booked
    r = run_planted(order_at="08:00:00.000"); assert r.daily["settlement"].iloc[0] != 0
def test_hour_edge_uses_prior_fit():  # (RF2) t = 01:00:00.5, L = 1 s -> 00:00 fit
    assert fit_for(planted_day().dm, ms("01:00:00.5") - 1000, strict=True).at == pd.Timestamp(ms("00:00"), unit="ms")
def test_missing_delivery_and_perp():  # (RF3) counted; completes
    r = run_planted(no_delivery=True, no_perp=True); assert r.counts["no_delivery"] >= 1 and r.counts["perp_missing"] >= 1 and np.isfinite(r.daily["pnl"].iloc[0])
def test_stale_underlying_holds_ratio():  # (RF3) 10 min without prints or candles: Mark.F = S * last F/S, counted, pnl finite
    r = run_planted(gap_min=10); assert r.counts["stale_und_marks"] > 0 and np.isfinite(r.daily["pnl"].iloc[0])
def test_terminal_reads_nothing_after_end():
    a, b = (run_planted(terminal=True, poison_after_end=p).daily["pnl"].iloc[0] for p in (False, True)); assert a == b
```

- [ ] **Step 2:** Run `pytest tests/test_sim.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement `sim.py`.**
  - `quote_inputs` runs once per day per (source, L).
  - Per order, only the skew, two `price_coin` calls, the limits and the depletion run.
- [ ] **Step 4:** Run `pytest tests/test_sim.py -v`. Expected: PASS.
- [ ] **Step 5: Commit:** "Event loop for one configuration-day".

### Task 10: Daily runner and its cache

**Files:** Create `src/optmm/runner.py`; Test `tests/test_runner.py`

**Interfaces:**
- Consumes: Tasks 1–9.
- Produces:
  - `runner.prepare(currency, days, cache, processes, split)`. It builds every `hour_fit` up to `lock.split_end(split, last=days[-1]).floor("h")` in parallel and writes `{cache}/day/{day}.pkl`: orders built with `include_combos=True` (`sim` drops combo orders unless `cfg.combos`), `MarkBook`, per-instrument print times from day − 2h, `prior_last` (last print before day − 2h; seeded from the 7 days before the first day, across split edges, then carried in date order), delivery (read by `date`) and funding.
  - `runner.day_inputs(currency, day, cache, terminal) -> DayInputs`. It is lock-checked before any read.
  - `runner.run_config(cfg, qcfg, days, cache, out, terminal_day, probes=None) -> pd.DataFrame`.
    - Checkpoints go to `{cache}/runs/{sizing_sha[:8]}/{cfg.key}/{day}.pkl` (keyed on the sizing hash), and a run resumes from them.
    - A split's first day starts flat.
    - Writes `{out}/runs/{cfg.key}/{daily,fills,hedges}.parquet`.
  - `runner.run_grid(cfgs, qcfg_of, days, cache, out, processes) -> pd.DataFrame`, with one configuration per spawn process.
  - `runner.check_manifest(cache, clear=False, sizing: Path | None = None)`. It stores `code_sha256` and `FROZEN_CFG`, and adds the sha256 of `sizing.csv` when that file first exists (`prepare` does not pin it); any mismatch raises `RuntimeError`. Every script takes `--clear-cache` and `out` (the results root; outputs and the cache both derive from it).

- [ ] **Step 1: Write the failing tests.**

```python
def test_resume_identical(store_root, tmp_path):  # (RF5) delete the last checkpoint -> identical rows
    prepare("BTC", DAYS, tmp_path, 1, "design"); a = run_config(CFG, QCFG, DAYS, tmp_path, tmp_path / "o1", DAYS[-1])
    next((tmp_path / "runs").rglob("2025-11-30.pkl")).unlink(); pd.testing.assert_frame_equal(a, run_config(CFG, QCFG, DAYS, tmp_path, tmp_path / "o2", DAYS[-1]))
def test_manifest_mismatch_refuses(tmp_path, monkeypatch):  # (RF5) code-hash change
    check_manifest(tmp_path); monkeypatch.setattr(config, "code_sha256", lambda: "changed")
    with pytest.raises(RuntimeError): check_manifest(tmp_path)
def test_manifest_records_sizing_once_it_exists(tmp_path):  # prepare does not pin it; a later change raises
    check_manifest(tmp_path); check_manifest(tmp_path, sizing=write_sizing(tmp_path, 1.0)); check_manifest(tmp_path, sizing=write_sizing(tmp_path, 1.0))
    with pytest.raises(RuntimeError): check_manifest(tmp_path, sizing=write_sizing(tmp_path, 2.0))
def test_split_start_flat(b_unlocked, store_root, tmp_path):  # first holdout day's pnl is the same with or without the design edge day before it
    a = run_config(CFG, QCFG, [D_EDGE, D_HOLD1], tmp_path, tmp_path / "a", D_HOLD1); b = run_config(CFG, QCFG, [D_HOLD1], tmp_path, tmp_path / "b", D_HOLD1)
    assert a.iloc[-1]["pnl"] == approx(b.iloc[0]["pnl"])
def test_listed_seeded_across_edge(b_unlocked, store_root, tmp_path):  # instrument printed 2025-11-28 is listed for a 2025-12-01 order
    prepare("BTC", [D_HOLD1], tmp_path, 1, "holdout"); inp = day_inputs("BTC", D_HOLD1, tmp_path, False)
    assert inp.prior_last[INST] == LAST_1128 and listed(inp.orders, inp.print_t, inp.prior_last, 1000)[0]
def test_combos_only_in_combo_row(store_root, tmp_path):  # same day cache; c0 has no combo fills, c1 may
    c0, c1 = (run_config(replace(CFG, combos=c), QCFG, DAYS, tmp_path, tmp_path / f"c{int(c)}", DAYS[-1]) for c in (False, True))
    assert c1["n_fills"].sum() > c0["n_fills"].sum() and len(list((tmp_path / "day").glob("*.pkl"))) == len(DAYS)
def test_lock_before_cache_read(b_locked, tmp_path, monkeypatch):  # holdout checkpoint on disk; BLocked; pickle.loads never called
    (tmp_path / "day").mkdir(); (tmp_path / "day" / "2025-12-02.pkl").write_bytes(b"x")
    for n in ("load", "loads"): monkeypatch.setattr(pickle, n, lambda *a, **k: pytest.fail("cache read"))
    with pytest.raises(BLocked): day_inputs("BTC", ts("2025-12-02"), tmp_path, False)
```

- [ ] **Step 2:** Run `pytest tests/test_runner.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement `runner.py`.**
- [ ] **Step 4:** Run `pytest tests/test_runner.py -v`. Expected: PASS.
- [ ] **Step 5: Commit:** "Daily runner with day cache, checkpoints and manifest".

### Task 11: Design grid, sizing and selection

**Files:** Create `src/optmm/select.py`, `src/optmm/report.py`, `scripts/run_design.py`; Test `tests/test_select.py`

**Interfaces:**
- Consumes: `runner`, `fair.quote_inputs` (ssvi, `L_ms=0`), `quote.unit_greeks`, `stats.hac_t`, `markouts.compute`.
- Produces:
  - `select.flow_greeks(orders, qi, dm) -> pd.DataFrame`: day, bucket, signed vega, signed Γ$ and size, for in-scope orders.
  - `select.sizing(flow, Q) -> dict`, with `V_ref`, `G_ref`, `med_vega`, `med_gamma` and `med_size`.
  - `select.grid_cfgs(currency) -> list[SimCfg]`.
  - `select.summarize(daily: dict[str, pd.DataFrame]) -> pd.DataFrame`, with key, mean, sd, `hac_t` (5 lags), n_days and fill_days.
  - `select.pick(summary) -> str`.
  - `select.rolling(daily) -> pd.DataFrame`, with expanding monthly origins from month 2.
  - `select.frozen(summary, chosen) -> dict`, with chosen, other_source, kappa0 and kappa_alt.
  - `report.by_bucket(fills) -> pd.DataFrame` in long form: `by` (moneyness, tenor, size_decile or hour), `level`, `edge_ref`, `edge_own`, `edge_mark` and the markout columns.
  - `scripts/run_design.py`, with `main(currency="BTC", stages=None, smoke=False, days=None, out=None, processes=None, clear_cache=False) -> int`. `smoke=True` shrinks the grid to fair {ssvi, mark} × h 2 × κ {0, 1} × b 1 and skips `bench` and `rolling`.
    - Stages: `prepare flow sizing bench grid select rolling frozen markouts attribution`.
    - Outputs go to `results/design/{CUR}/`.
    - ETH runs only `prepare flow sizing`.

- [ ] **Step 1: Write the failing tests.**

```python
def test_sizing_formula(): assert sizing(flow_bucket0_daily_net([2, -4, 6], size_median=2), 1.0)["V_ref"][0] == approx(5 * 4 * 1 / 2)
def test_pick_excludes_low_fill_days():  # best t at 94% of max fill-days -> excluded; 95% stays
    s = pd.DataFrame({"key": ["A", "B"], "mean": [1.0, 1.0], "sd": [1.0, 1.0], "hac_t": [3.0, 2.0], "n_days": [365, 365], "fill_days": [94, 100]})
    assert pick(s) == "B" and pick(s.assign(fill_days=[95, 100])) == "A"
def test_rolling_no_lookahead():  # changing the last month changes only the last origin's row
    a, b = rolling(daily_of(months=4)), rolling(daily_of(months=4, last_month_shift=100.0)); assert a.iloc[:-1].equals(b.iloc[:-1]) and not a.equals(b)
def test_frozen_kappa_alt():  # chosen kappa 0 -> alt 1; chosen 3 -> alt 3
    S = pd.DataFrame({"key": [c.key for c in grid_cfgs("BTC")]}); K = lambda k: f"BTC_ssvi_h2_k{k}_b1_L1_q0.5_ct_c0"
    assert frozen(S, K(0))["kappa_alt"] == K(1) and frozen(S, K(3))["kappa_alt"] == K(3) and frozen(S, K(3))["kappa0"] == K(0)
def test_grid_size(): assert len(grid_cfgs("BTC")) == 54
def test_by_bucket_columns():
    t = by_bucket(planted_fills()); assert {"by", "level", "edge_ref", "edge_own", "edge_mark", "mo_d5"} <= set(t.columns) and set(t["by"]) == {"moneyness", "tenor", "size_decile", "hour"}
```

- [ ] **Step 2:** Run `pytest tests/test_select.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4:** Run `pytest tests/test_select.py -v`. Expected: PASS.
- [ ] **Step 5: Box run.**
  - `rbox bg optmm-design '… scripts/run_design.py --currency BTC --stage prepare flow sizing bench --processes 4'`. The bench must give at most 120 s per configuration-month; otherwise profile before going on.
  - Then run the remaining stages, and ETH `prepare flow sizing`.
  - `rbox pull results/design`.
- [ ] **Step 6: Commit:** "Design sizing, grid and selection", then commit the results as "Design-period results".

### Task 12: Power, coverage, prereg helper, unlock

**Files:**
- Create: `src/optmm/infer.py`, `scripts/prereg_tables.py`, `PREREGISTRATION.md`
- Test: `tests/test_infer.py`, `tests/test_design_locked.py`

**Interfaces:**
- Consumes: `stats._lrv`, `stats.hac_t`, the design outputs.
- Produces:
  - `infer.hac_lower(x, lags=5, alpha=0.05, crit=None)`, `infer.hac_ci(x, lags=5, level=0.95)`.
  - `infer.weekly(x)`, `infer.weekly_lower(x, alpha=0.05)`.
  - `infer.mde(x_design, n_holdout, method, lags=5)`:
    - hac: `(z.95 + z.8)·sqrt(_lrv(x, 5)/n)`;
    - weekly: `(t.95 + t.8)·sd_week/sqrt(52)`.
  - `infer.stationary_indices(n, mean_block, n_boot, rng)`.
  - `infer.coverage(x, n_holdout=365, mean_block=5, n_sims=2000, seed=0)`.
  - `infer.size_check(x, n_holdout=365, n_sims=2000, seed=0) -> dict` with `fpr` and `crit`.
  - `infer.decide_q1(lower, mde, delta)` returns one of "edge exists", "no evidence", "underpowered" or "undetermined".
  - `infer.q2(diff, lags=5)`.
  - `infer.q3(x_alt, x0, delta, mde, method, n_boot=10000, seed=0) -> dict` with `verdict` and `sd_ratio_hi` (the bootstrap 95% upper bound of SD(κ_alt)/SD(κ=0)); `mde` is the pre-registered design MDE of the daily κ_alt − κ0 difference (a row of `power.csv`).
  - `scripts/prereg_tables.py`, with `main(currency="BTC", out=None) -> int`. It writes `power.csv`, `coverage.csv`, `size.csv` and `delta.csv`, and records the method in `frozen.json`.

- [ ] **Step 1: Write the failing tests.**

```python
def test_hac_lower_iid():
    x = RNG.normal(1, 1, 10000); assert x.mean() - hac_lower(x) == approx(1.645 * x.std(ddof=1) / 100, rel=0.05)  # the margin, not the bound
def test_mde_5_lags(): assert mde(x, 365, "hac") == approx(2.4865 * np.sqrt(stats._lrv(x, 5) / 365), rel=1e-4)
def test_coverage_iid(): assert abs(coverage(RNG.normal(size=365)) - 0.95) < 0.02
def test_size_check_skewed(): assert size_check(-RNG.lognormal(0, 1.5, 365))["crit"] > 1.645  # left-skewed x -> heavy upper t tail
@pytest.mark.parametrize("a,v", [((0.1, 1, 1), "edge exists"), ((-0.1, 0.5, 1), "no evidence"), ((-0.1, 2, 1), "underpowered"), ((0.1, 1, 0), "undetermined")])
def test_decide_q1(a, v): assert decide_q1(*a) == v
def test_q3_rules():
    x0 = RNG.normal(0, 10, 365); xa = 0.5 * x0 + RNG.normal(0, 0.1, 365)
    assert q3(xa, x0, 1.0, 0.5, "hac")["verdict"] == "skew helps" and q3(x0, x0, 1.0, 0.5, "hac")["verdict"] == "no evidence" and q3(x0, x0, 1.0, 2.0, "hac")["verdict"] == "underpowered"
def test_joint_bootstrap_pairs_days():  # identical series resampled on the same days -> SD ratio is 1 in every draw
    x = RNG.normal(0, 1, 365); assert q3(x, x, 1.0, 0.5, "hac")["sd_ratio_hi"] == approx(1.0)
def test_full_design_pipeline_locked(b_locked, a_locked, store_root, monkeypatch, tmp_path):
    # store loaders also raise on any date >= 2025-12-01; synthetic store 2025-11-27..30
    run_design.main("BTC", smoke=True, days=("2025-11-28", "2025-11-30"), out=tmp_path)
    prereg_tables.main("BTC", out=tmp_path)
```

- [ ] **Step 2:** Run `pytest tests/test_infer.py tests/test_design_locked.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4:** Run `pytest -q`. Expected: PASS.
- [ ] **Step 5: Produce the tables.** Run `scripts/prereg_tables.py --currency BTC` on the box against the design results, pull them, and commit the CSVs and the updated `frozen.json`: "Pre-registration tables".
- [ ] **Step 6: Write `PREREGISTRATION.md`.** It records:
  - the frozen set, with the sha256 of `frozen.json`;
  - `V_ref` and `G_ref`;
  - δ, the inference method, the MDEs and the size-corrected critical value;
  - the Q1–Q3 rules and the secondary estimates;
  - the sensitivity and descriptive lists;
  - the terminal valuation;
  - the 54-way selection and the rolling-origin estimate;
  - **the disclosure** that A's holdout results were seen on 2026-12-19, before B was frozen;
- **the `iv` caveat**, next to the disclosure: A's reference fit reads `iv` (`snapshot.clean` drops `iv ≤ 0`, `costs.spread_proxy` buckets by `iv`), and the anti-goal pins cover flow, fair and quote only;
- the named fill-rule assumptions, including VWAP over several through-prints on a crossed fill.

  Commit: "Pre-registration".
- [ ] **Step 7: Unlock.**
  - Run `python scripts/unlock_holdout.py`.
  - Commit `HOLDOUT_UNLOCK` with the message "Unlock holdout".
  - Run `python scripts/check_unlock_order.py`. Expected: `unlock order ok`.

### Task 13: Holdout runner

**Files:** Create `scripts/run_holdout.py`; Test `tests/test_holdout.py`

**Interfaces:**
- Consumes: `runner`, `markouts.compute`, `infer`, `report.by_bucket`, and `results/design/{CUR}/frozen.json` and `sizing.csv`.
- Produces: `scripts/run_holdout.py`, with `main(currency="BTC", stages=None, smoke=False, out=None, processes=None, clear_cache=False) -> int`.
  - It refuses unless the holdout is unlocked and the sha256 of `frozen.json` matches the prereg: `main` returns 1 and writes nothing.
  - Stages:
    - `prepare`;
    - `frozen`: chosen, other-source best, and the Q3 variant that is not the chosen one (three distinct runs; the Q3 pair aliases the chosen run);
    - `sensitivity`: q0, q1, L5, L60, combos, crossed-withdraw, and ETH (its own cache, prepared for the holdout);
    - `markouts` (leave-out);
    - `endpoints`: Q1 with its decomposition, both secondaries with HAC CIs and the liquidation row; Q2 (ssvi − mark); Q3;
    - `descriptive`;
    - `summary` (`summary.json`).
  - Outputs go to `results/holdout/{CUR}/`.

- [ ] **Step 1: Write the failing tests.**

```python
def test_refuses_without_unlock(b_locked, tmp_path):
    assert run_holdout.main("BTC", out=tmp_path) == 1 and not (tmp_path / "holdout").exists()
def test_refuses_changed_frozen(b_unlocked, tmp_path):
    write_design_outputs(tmp_path, frozen={"chosen": "x"}, prereg_sha="deadbeef"); assert run_holdout.main("BTC", out=tmp_path) == 1 and not (tmp_path / "holdout").exists()
def test_endpoints_planted():  # known series -> Q1 "edge exists", Q2 CI excludes 0, Q3 per rule
    x, y = RNG.normal(1, 1, 365), RNG.normal(0, 1, 365); lo, hi = hac_ci(x - y)
    assert decide_q1(hac_lower(x), mde(x, 365, "hac"), 0.1) == "edge exists" and lo > 0 and q3(0.5 * x, x, 1.0, 0.5, "hac")["verdict"] == "skew helps"
def test_edges(b_unlocked):  # first day flat: test_split_start_flat (T10); liquidation sign: test_liquidation_adj_negative (T7)
    assert lock.split_end("holdout") == ts("2026-11-30 23:59:59") and lock.days("holdout")[0] == ts("2025-12-01") and len(lock.days("holdout")) == 365
```

- [ ] **Step 2:** Run `pytest tests/test_holdout.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4:** Run `pytest -q`. Expected: PASS.
- [ ] **Step 5: Box run, once.** `rbox bg optmm-holdout '… scripts/run_holdout.py --currency BTC --processes 4'` (its `prepare` also prepares ETH holdout days), then pull the results. Never rerun to change a result.
- [ ] **Step 6: Commit:** "Holdout runner", then commit the results as "Holdout results".

### Task 14: Forward validation

**Files:** Create `src/optmm/books.py`, `scripts/run_forward.py`; Test `tests/test_books.py`

**Interfaces:**
- Consumes: `download.run_day`, `runner`, `fits.ssvi_iv`, `black76.implied_vol`.
- Produces:
  - `books.BOOKS_ROOT = ~/vol-surface-data` (where A's recorder writes), not `$OPTMM_DATA`.
  - `books.load_books(currency, start, end, root=BOOKS_ROOT) -> pd.DataFrame`, with ts, instrument_name, bid_price, ask_price, mark_price, mark_iv and underlying_price.
    - It reads `{root}/forward/books/{CUR}/{day}.jsonl.gz`, lock-checked per day.
    - A truncated gzip tail is skipped.
  - `books.beat_share(fills, books) -> float`: the share of fills that beat the last snapshot at or before them.
  - `books.inside(probes, books) -> pd.DataFrame` with bool columns `inside_bid`, `inside_ask` and `missing_side`: inside means best_bid < price < best_ask. Rows missing a side are counted.
  - `books.fill_rate_inside(inside, fills, window_ms=300_000) -> float`.
  - `books.missed_flow_upper(share_inside, fill_rate) -> float`.
  - `books.mid_offset(books, fit_at, dm_at) -> pd.DataFrame`: mid IV − SSVI IV in vol points, by bucket.
  - `scripts/run_forward.py`, with `main(currency="BTC", stages=None, out=None, clear_cache=False) -> int`. Its cache is the `forward` split's.
    - `download`: `download.run_day(cur, d, $OPTMM_DATA)` from 2026-11-23 to yesterday.
    - `simulate`: the chosen configuration from 2026-12-01 to yesterday (`last`; the terminal mark is that day's 23:00 fit), with `VOLSURFACE_DATA=$OPTMM_DATA` and probes at snapshot times from 2026-12-19.
    - `validate`: writes `results/forward/{CUR}/validation.csv` and `summary.json`.

- [ ] **Step 1: Write the failing tests.**

```python
def test_download_only_own_partition(b_unlocked, tmp_path, monkeypatch):  # run_day patched: every root == $OPTMM_DATA
    roots = []; monkeypatch.setenv("OPTMM_DATA", str(tmp_path)); monkeypatch.setattr(download, "run_day", lambda cur, d, root: roots.append(root) or {})
    run_forward.main("BTC", stages=["download"], out=tmp_path); assert roots and all(Path(r) == tmp_path for r in roots)
def test_beat_share():  # buy beats if price > best bid, sell beats if price < best ask
    fl = fills_df(t_ms=[T0] * 4, our_side=[1, -1, 1, -1], price=[0.0105, 0.0108, 0.0095, 0.0115]); assert beat_share(fl, book_df([(T0 - 1000, 0.0100, 0.0110)])) == 0.5
def test_inside_and_fill_rate():
    pr = pd.DataFrame({"ts": [T0, T0 + 300_000], "instrument_name": [INST] * 2, "bid": [0.0102, 0.0090], "ask": [0.0108, 0.0095]}); ins = inside(pr, book_df([(T0, 0.0100, 0.0110), (T0 + 300_000, 0.0100, np.nan)]))
    assert ins.inside_bid.tolist() == [True, False] and ins.missing_side.tolist() == [False, True] and fill_rate_inside(ins, fills_df(t_ms=[T0 + 60_000], our_side=[1], inst=[INST]), 300_000) == 0.5
def test_load_books_truncated_tail(b_unlocked, tmp_path):
    write_books_gz(tmp_path, "BTC", "2026-12-19", n_snapshots=3, truncate_tail=True); df = load_books("BTC", ts("2026-12-19"), ts("2026-12-19 23:59"), root=tmp_path); assert df.ts.nunique() == 2
def test_books_locked(b_locked, tmp_path):
    with pytest.raises(BLocked): load_books("BTC", ts("2026-12-19"), ts("2026-12-20"), root=tmp_path)
```

- [ ] **Step 2:** Run `pytest tests/test_books.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4:** Run `pytest -q`. Expected: PASS.
- [ ] **Step 5: Box run.** `rbox bg optmm-fwd '… scripts/run_forward.py --currency BTC'`, then pull `results/forward`.
- [ ] **Step 6: Commit:** "Forward fill-rule validation".

### Task 15: Figures, RESULTS.md, README

**Files:** Create `scripts/make_figures.py`, `RESULTS.md`; Modify `README.md`; Test `tests/test_figures.py`

**Interfaces:**
- Consumes: `results/holdout/BTC/` and `results/forward/BTC/summary.json`. Results only, never the store.
- Produces: `make_figures.main(holdout, out) -> list[Path]`, with four figures:
  - `cum_pnl_attribution.png`: cumulative P&L with its attribution stack;
  - `markout_curve.png`: markouts at 1 m, 5 m, 60 m, H1 and H2, by bucket;
  - `edge_vs_adverse.png`: by moneyness;
  - `inventory_vega.png`: by bucket, through time.

- [ ] **Step 1: Write the failing test.** `test_make_figures_smoke(tmp_path)`: on planted outputs, four non-empty PNGs exist.
- [ ] **Step 2:** Run `pytest tests/test_figures.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4:** Run `pytest -q && ruff check src tests scripts`. Expected: PASS.
- [ ] **Step 5: Write `RESULTS.md` from `summary.json`.** It covers:
  - Q1 with its decomposition and secondaries;
  - Q2 and Q3;
  - the descriptive tables and sensitivity rows;
  - the source, crossed and unfitted shares;
  - the forward check, labelled "a sanity check, not a calibration".
- [ ] **Step 6: Write `README.md`.**
  - The verdict comes first.
  - Then the limitations, fill-rule assumptions first: optimistic front-of-queue, pessimistic missed flow, crossed fills (VWAP over several through-prints), q.
  - Then:
    - perp-fallback staleness of up to 60 s;
    - A's fit reading `iv` (the `iv ≤ 0` filter and the proxy's moneyness);
    - A's holdout seen before the freeze;
    - funding reported, not netted;
    - why the C++ engine is not used.
- [ ] **Step 7: Commit:** "Figures, results and README".
