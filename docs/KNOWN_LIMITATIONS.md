# APEX — Known Limitations

Honest list of what does not work yet, works partially, or is a known risk.
Ordered roughly by impact.

## Operational validation on 6 December 2026

| Area | Readiness | Observed evidence and remaining work |
|---|---|---|
| Local API, scheduler, and research views | VERIFIED | Both services ran locally. Dashboard and API paths were exercised against the working database. |
| Stored daily price quality | PARTIALLY VERIFIED | The 50-symbol API samples contained 50 fresh histories for India and 48 for the US. The sample does not establish full-universe or point-in-time accuracy. |
| Intraday data | PARTIALLY VERIFIED | Both baskets returned the last completed session. In-session latency, licensed tick data and venue-specific auctions remain unverified. |
| Prediction outcomes | PARTIALLY VERIFIED | Exact matched-session evaluation was tested with known prices. The working ledger had 254 baseline records, including 121 same-day duplicates, and zero matured outcomes. |
| Recommendation evidence | PARTIALLY VERIFIED | Both 5 December briefings abstained. The 6 December rebuild used 4 December features, produced one qualified India candidate, and abstained on all US candidates after the US validation score failed its gate. Live forward skill and execution costs have yet to be validated. |
| Collective verdict | PARTIALLY VERIFIED | Existing seven-domain verdicts expose evidence and conflicts. Full business coverage, independent model contribution, and historical reproducibility require further validation. |
| News, event, ownership, and governance research | PARTIALLY VERIFIED | US event statistics and Reliance ownership returned stored records. The latest Reliance ownership period was 30 September 2026. Source verification, linkage accuracy, and broader coverage need separate testing. |
| Fundamental and risk research | PARTIALLY VERIFIED | AAPL company report and risk APIs returned stored evidence and risk measures. A source-to-ratio reconciliation and out-of-sample risk calibration remain open. |
| ML registry and orchestration | PARTIALLY VERIFIED | The API reported 11 investigation capabilities and an empty model registry. Saved briefing holdout results exist outside the registry. Model registration, training lineage, and adaptive investigation coverage need verification. |
| Full point-in-time coverage and global readiness | NOT VERIFIED | Confirm historical data availability, survivorship, regulatory disclosures, model dependence, and expansion beyond the running India/US service before claiming readiness. |

The rebuilt forecasts use separate unlabeled inference rows and exclude
benchmark labels whose future comparison is unavailable. Quantile validation
uses a purged date split when label-end dates are available. These fixes
do not establish live model skill or a fully point-in-time historical panel.
The local 3B Ollama classifier produced a structured smoke-test response.
This verifies connectivity and schema conformance, while semantic extraction
quality remains subject to evidence review.

## Coverage gaps

1. **NSE SME universe missing.** The SME listing CSV endpoint returns 404.
   SME securities are specified in the requirements but currently uncovered.
   Fix: find the current NSE SME/Emerge listing endpoint or use BSE SME
   scrip list; add to `connectors/india.py::sme_universe`.

2. **US universe is over-broad.** EDGAR `company_tickers.json` returns ~10.3k
   filers including delisted, bankrupt, and non-exchange entities. They are
   ingested (useful for historical/PIT testing) but pollute the "active"
   universe until a yfinance-exchange enrichment pass filters them.
   `market_data_us` currently wastes cycles on delisted tickers.

3. **BSE-only symbols lack price mapping.** BSE scrip codes are stored but
   `yfinance` symbol is `None`; BSE-only listings get no OHLCV until a
   BSE→Yahoo mapping is built.

4. **Intraday coverage is a sample.** The market monitor polls Yahoo Finance
   five-minute bars for an India and US basket. Provider delays, past sessions,
   forming bars, and fallback prices affect what is shown. Regular-session
   labels use a schedule with a partial exchange holiday calendar. Live
   scanner-wide breadth and exchange-feed latency are unverified.

5. **Derivatives data thin.** F&O OI/IV/PCR is "where reliable data exists"
   — currently yfinance options chains only; labelled delayed/incomplete.

## Data quality risks

6. **yfinance rate limits.** ~400 symbols/run × hourly will hit Yahoo
   throttling on a residential connection. The worker checkpoints progress
   and resumes, but expect degraded runs. Mitigation: reduce universe slice,
   increase interval, or add a second provider later.

7. **Feed failures are normal.** Reuters DNS, MarketWatch 400, Moneycontrol
   503 observed on first run. Feeds are config-driven; prune dead ones in
   `config.py` periodically.

8. **Duplicate news.** Same story across ET/Livemint/BS is deduplicated by
   URL hash only; near-duplicate detection is the entity/event layer's job
   and is still basic.

9. **Corporate actions not yet normalised.** Splits/dividends from yfinance
   `auto_adjust=True` are handled implicitly, but explicit corp-action
   tracking (for PIT correctness) is not implemented.

## AI layer

10. **Ollama benchmarked on the dev box.** `ornith-1.5:9b` measured
    ~2.2 tokens/sec on CPU (122s for 256 tokens, ~6GB RAM) — fine for the
    deep-analysis pass (materiality ≥ 0.7, capped at 5/run) but far too slow
    for routine classification. `qwen2.5:1.5b-instruct` is configured as the
    small model for routine work. Re-benchmark on the actual i5-1155G7
    laptop; if ornith is similarly slow there, keep the large-model floor at
    0.7 or raise it.

11. **LLM output is advisory.** Schemas validate shape, not truth. The spec's
    rules (no invented numbers, no trade decisions) are enforced by prompt +
    deterministic downstream checks, not guaranteed.

## Predictions / validation

12. **Prediction ledger is young.** Walk-forward/purged validation machinery
    exists (`apex.predictions.ledger`, `backtest_evaluation` worker) but has
    no resolved outcomes yet — needs weeks of accumulated predictions.

13. **No production model yet.** Baseline interpretable models first, per
    spec. XGBoost/LightGBM are installed-capable but not yet justified by
    data volume.

## Ops

14. **Windows dev, Linux target.** Everything runs on Windows now; systemd
    units in `apex/deploy/` are written but untested on the actual laptop.
    `msvcrt` lock fallback in screener is Windows-only; Linux uses `fcntl`.

15. **Single point of failure.** Laptop-hosted SQLite + parquet. No backup
    strategy implemented yet — `data/` should be backed up or synced.

16. **Dashboard covers key views, not all 26 spec pages.** `apex.api.main`
   exposes overview, universe coverage, workers+system metrics, scores,
   events, regime, predictions, prediction metrics, documents/filings,
   security detail, alerts. Missing dedicated pages: technical charts
   (TradingView Lightweight Charts), watchlists UI, research assistant,
   derivatives panel. The JSON API has the data; pages are Phase-8 polish.

## Phase-map status (latest spec revision)

- **Phase 3 ISIN dedup**: NSE `EQUITY_L.csv` ISIN now captured; same-ISIN
  cross-exchange listings share one issuer (tested). BSE scrip list has no
  ISIN field — BSE↔NSE dedup still relies on name matching until a BSE ISIN
  source is wired.
- **Phase 10 hypothesis registry**: `hypotheses` table + API live. Results
  require method+metrics (400 without). No automated evaluation worker yet —
  hypotheses are evaluated manually/via screener CLI for now.
- **Phase 8 common signal interface**: `signals` table +
  `apex/integrations/screener_bridge.py` + `GET/POST /api/signals`
  (`/api/v1/signals` alias). Screener screens now emit normalized `Signal`
  rows (security_id, direction, value, observed_at vs available_at, evidence,
  risk_flags) instead of CLI-only output. Verified against a real
  `screener screen -m us -c ema --csv` run (NASDAQ:/NYSE: prefixed tickers,
  BRK.B→BRK-B mapping, same-day dedupe). Caveats: screener emits ranks not
  calibrated confidence (`confidence=None`); a full-universe screen takes
  ~10+ min so ingest is on-demand/small-limit; India screens need the
  `--universe` path for exactness.
- **Strategy registry** (`apex/strategies/registry.py` + `GET /api/strategies`,
  `/api/v1/strategies`): 23 entries — 16 screener criteria + 7 APEX-native
  analyzers — each with family, markets, required data, params, limitations,
  benchmark, validation status. All currently `unvalidated` (honest: no
  out-of-sample evidence yet).
- **APEX-native signals**: `signal_synthesis` worker (hourly, registered as
  worker #22) converts strong SignalScore pillars (>=70) into `Signal` rows
  (`apex:technical_setup`, `apex:momentum`, `apex:event_quality`,
  `apex:opportunity_score`, ...). Verified live: 13 signals emitted from 300
  real scores (ABNB/ADP/AAPL/ABBV). Confidence = pillar/100 — a ranking,
  not a calibrated probability (stated in each row). Same-day dedupe.
- **Phase 13 logrotate**: `apex/deploy/apex-logrotate.conf` added.
- **India prices**: verified — RELIANCE.NS ingested (271 bars, fresh).
  `market_data_in` worker covers the rest incrementally (400/run).

## Newer modules (this revision)

- **Growth inflection** (`apex/analysis/growth.py`): uses yfinance *current*
  quarterly statements — explicitly `pit=False`. True point-in-time
  fundamentals still come from the screener/GMS PIT engines. Verified live:
  returns real acceleration metrics (e.g. 20MICRONS +25pp revenue accel).
- **Unusual activity** (`apex/analysis/anomaly.py`): RVOL/price-shock/
  52w-high/volume-z/OBV-divergence flags over the parquet store. Verified:
  44 flagged US symbols on first scan. On-demand endpoint — full-universe
  scan takes ~1-2 min; should become a scheduled worker writing results.
- **Watchlists**: table + CRUD API live. No UI page yet.
- **People/government contracts/policy exposures/research reports/
  document chunks**: schema added (spec §11, §18, §21). No collectors yet —
  political-business intelligence (TN/TVK seed) is schema-ready but has no
  data source wired; do not treat empty tables as coverage.
- **`/api/v1` aliases**: spec §22 routes mapped to existing logic. Missing
  spec routes: `/backtests` (use screener CLI), `/technical` chart endpoint
  (needs Lightweight Charts frontend), broker routes (intentionally absent).
- **Tests**: `tests/apex/test_units.py` — 18 tests covering indicators,
  classifier, entities, anomaly, growth, fundamentals, DB roundtrip.
  `pytest tests/apex -q` → all pass. Provider/integration tests still absent.

## Quant rigor additions (latest revision)

- **Factors** (`apex/analysis/factors.py`): Piotroski F-score (9 tests,
  missing→None never fabricated) + Greenblatt ROC/EY. Verified live on
  AAPL (8/9 evaluable). CLI `python -m apex factors AAPL`; API
  `/api/securities/{id}/factors`. yfinance annual statements only — not
  point-in-time; India coverage thinner.
- **PIT backtest engine** (`apex/analysis/backtest.py`): trailing-data
  signal rules, next-bar-open entry, horizon exit, round-trip costs,
  date-matched benchmark, full metric suite. CLI `python -m apex backtest`.
  Verified live: sma200 on 30 US symbols → 3 trades (small sample, honest).
  Limitation: ~1y stored bars → 12-1 momentum unevaluable (n=0, reported
  not fabricated); no regime/sector splits yet; delisted names absent
  (survivorship caveat).
- **Model eval** (`apex/ai/evaluate.py` + `apex/eval/news_classification.jsonl`):
  frozen 24-item hand-labeled dataset from real DB headlines. Measured:
  qwen2.5:1.5b → 100% schema / 75% etype / 100% rel / 12 tok/s;
  ornith-1.5:9b → 100% schema / 66.7% / 66.7% / 2.1 tok/s. ornith is NOT
  better on routine classification — routing keeps it for deep_extract.
  Sample sizes are small (8 and 3) — directional evidence only.
- **Model router** (`apex/ai/router.py`): task→model via env-configured
  routes; registry carries measured bench notes.
- **Tests**: 31 pass + 1 conditional skip. New coverage: Piotroski/Greenblatt
  math + missing-data handling, PIT no-lookahead + cost deduction, metric
  edge cases, adversarial (missing symbol→None, tiny-frame anomaly, schema
  rejection).

## Security

17. **No auth on the API.** `apex.api.main` binds 127.0.0.1 by default;
    do not expose it beyond localhost without adding auth.

18. **EDGAR UA is a placeholder** (`admin@example.com`). Set
    `APEX_SEC_USER_AGENT` in `.env` to a real contact before heavy use —
    SEC may throttle poorly-identified clients.

## Quantitative layer (this cycle)

20. **Model zoo backbone exists; heavy families are stubs.**
    `apex.ml.zoo` registers 38 models across 6 families — 19 runnable
    today (numpy + sklearn classical/tree + xgboost + lightgbm;
    statsmodels/arch installed for upcoming ARIMA/GARCH runners).
    Deep learning (torch), foundation models (Chronos/TimesFM),
    graph nets, and RL are *registered with dep gates and honest
    notes* — none are implemented; each needs its training loop,
    licence check, and the same time-split validation before it can
    claim anything. First real compare (US, task C_outperform, 20d,
    4.7k rows): HGB AUC 0.558 — weak but honest; 1y daily bars are
    the binding data constraint, not the model choice.

21. **PIT fundamentals panel exists but is accrual-limited.**
    `apex.analysis.pit_panel` reconstructs "what was knowable at date D"
    from `FundamentalSnapshot` history (availability = `filed_at` else
    `retrieved_at`). However snapshots store *current* metrics with
    `period_end = retrieval date` — they are PIT w.r.t. retrieval, not
    fiscal period; true fiscal-period PIT needs statement-level filed_at
    population. The table was empty at build time, so multi-date factor
    ICs accrue only as the fundamentals worker runs.

22. **Sizing is comparison-only.** `apex.analysis.sizing` ports the
    screener rules (equal_slot, reinvested_equal_slot, fixed_fraction,
    fixed_risk, atr_risk, inverse_vol) and is consumable via
    `apex size` / `GET /api/sizing` — but APEX's backtester still
    evaluates signals, not positions; nothing turns budgets into fills.

23. **Magic Formula screen uses current fundamentals.** `apex magic`
    ranks a bounded caller-supplied universe on latest annual EBIT/EV —
    no delisted names, no PIT vintages, ~3 yfinance calls per symbol.
    Non-positive EV/invested-capital denominators are nulled (a negative
    EV once produced a bogus +581% earnings yield — fixed and covered by
    `input_coverage` reporting).

24. **Event-study dependence.** CARs across events of the same type are
    cross-correlated; significance testing would need clustering/PCR —
    currently only mean/std/SE reported.

25. **Min-variance is approximate.** Long-only GMV via clip+renormalise,
    not the true constrained QP (no scipy). Shrinkage helps but
    estimation error dominates at ~1y windows.

26. **yfinance D/E inconsistency.** `debtToEquity` arrives as ratio or
    percent depending on ticker; screens normalise >10 → /100 heuristic.

27. **Deflated Sharpe is approximate.** Assumes ~iid returns; fat tails
    and autocorrelation degrade it. DSR is a necessary screen, not a
    proof of edge.

28. **Pairs backtest exists but is crude.** `pairs_backtest` does
    PIT hedge refits, z-score entries/exits, per-leg costs, stop/max-hold
    — but models spread P&L in log-return space, ignores borrow/locate
    fees on the short leg, dividends, and corporate actions. Live check
    (MSFT/GOOGL 3y): 66% win rate yet −25% total return — costs and
    non-stationary drift dominate, exactly as the caveat warns.

29. **Monte Carlo bootstrap resamples history.** Regime breaks and tail
    events outside the sample are invisible by construction.

30. **New portfolio schemes are unvalidated.** Risk parity / vol
    targeting / max-div use sample covariance — estimation error is the
    binding constraint; compare vs equal_weight before trusting.

31. **Options are US-only via yfinance.** India F&O requires the
    screener NSE bhavcopy layer — not yet wired into the apex API.

32. **Keyword search is lexical, not semantic.** `apex.research.search`
    does IDF-weighted token matching over resources/documents/news — no
    embeddings, no vector store. Good for exact-concept lookup
    ("magic formula", "deflated sharpe"), weak on paraphrase.

33. **Cost schedules are approximations.** 2024-25 retail fee
    schedules; broker-specific pricing, intraday vs delivery, and
    historical fee regimes differ — the breakdown is exposed so users
    can adjust.

34. **Lifecycle reaper is pillar-scoped.** Only apex:pillar and
    apex:opportunity_score signals get INVALIDATED on condition loss;
    screener-bridge signals keep their emitted state (no condition
    feed wired for them yet).

35. **Full-universe screener screens are slow.** Default `screen`
    without --universe exceeded 280s on i5-class hardware; universe-
    scoped runs (sp500 ~8s warm) are the practical path.

36. **Walk-forward validation exists but is young.** `apex.ml.walkforward`
    runs walk_forward / rolling / purged_cv splitters with embargo and
    label-span protection; pooled OOS metrics are reported per fold.
    Results are honest but the stored price history (~1y daily bars) is
    still the binding constraint on statistical power — more history
    will improve every downstream number.

37. **Ensembles are unweighted.** `apex.ml.ensemble` supports uniform,
    inverse-error weighted, and rank voting, but weights are fixed or
    inverse-error — no learned stacking meta-learner yet.

38. **Recommendations are research output.** `apex recommend` ranks via
    ensemble score + enrichment (fundamentals, catalysts, ATR
    invalidation); the thesis text is assembled from real fields only.
    It does not size positions, and "strongest historical validation"
    badges come from the last registry eval — rerun wf-eval before
    trusting them.

39. **Alpha search is bounded, not exhaustive.** `alpha-search` screens
    zoo x task x feature-block candidates (max_evals cap), confirms via
    walk-forward, and applies binomial + multiple-testing correction —
    but the candidate space is deliberately small and selection-bias
    correction is approximate.

40. **Statistical runners are univariate.** `apex.ml.statistical` fits
    ARIMA/SARIMA/GARCH/EGARCH/Kalman/HMM per series — they answer "what
    does this series' own dynamics imply", not cross-sectional
    questions, and are baselines panel models must beat. HMM needs
    hmmlearn which has no cp314 wheel (build fails); it is dep-gated
    and reports an honest error until that resolves.

41. **Quantile bands are approximate.** `apex.ml.quantile` fits one
    HistGB per quantile (pinball loss) — bands can cross slightly since
    fits are independent; median/IQR are the reliable outputs.

42. **Permutation importance is tail-only.** `apex.ml.importance`
    shuffles features on the last 30% of the panel; with ~1y of daily
    bars the test fold is small, so importances near zero are
    inconclusive rather than proof of uselessness.

43. **Canonical contracts now persist but coverage is partial.**
    feature_definitions (35 feats), model_runs, alpha_candidates/
    experiments, stock_rankings, recommendation_snapshots, and
    ensemble_predictions are live tables with writers wired into
    evaluate/recommender/alphasearch. Gaps: rankings snapshot only the
    top-N picks (not full cross-section), ensemble_predictions cover
    predict_latest top-50 only, and no scheduled job yet writes them
    daily — run `apex recommend` (or wire a worker) to accrue history.

44. **Deep family is CPU-real but shallow.** torch 2.15.0+cpu installed;
    apex.ml.deep provides MLP/ResMLP/LSTM wrappers (sklearn-compatible,
    same walk-forward gates). LSTM requires --sequence flattened data.
    TCN/transformer_ts/patchtst/nbeats/deepar remain stubs — they need
    sequence-native architectures, not just wrappers.

45. **Foundation eval is univariate-only.** apex.ml.foundation runs
    Chronos (verified live on MSFT returns) and TimesFM adapters with
    rolling-origin eval vs naive/drift. Results validate the forecast
    pipeline, NOT stock selection — a good return forecast does not
    make a ranking model.

46. **CatBoost installed** (1.2.10) — catboost_clf/reg runnable.
    Graph (GCN/GraphSAGE) and RL (PPO/A2C) remain stubs: torch is now
    present but they still need torch_geometric/stable_baselines3 plus
    relationship data / env specs that don't exist yet.
