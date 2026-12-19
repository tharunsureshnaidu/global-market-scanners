# APEX Runbook — how to run everything (simple version)

Everything runs from `C:\Users\SI1107\fin\global-market-scanners` on
Windows; on Linux the same commands work — just use `python`/`pytest`
instead of `.\.venv\Scripts\python.exe`.

## Start the installed Linux services

Run from the repository root. The user services manage the scheduler and API
separately, so both need to be active.

```bash
systemctl --user start apex-scheduler apex-api
systemctl --user status apex-scheduler apex-api --no-pager
```

Open [APEX](http://127.0.0.1:8700/). For an installation without user services,
run `.venv/bin/python -m apex init-db` once, then run
`.venv/bin/python -m apex run` and
`.venv/bin/python -m apex api --host 127.0.0.1 --port 8700` in separate terminals.

- **Stock Shortlist** is the starting screen. Choose India, the US, or both
  and request 10, 12, or 15 names. Candidates need a current scored setup and
  dated profitability evidence. Expand **Evidence & risks** for source links,
  promoter and insider disclosures, fundamentals, and policy or procurement
  records. The 20-session briefing badge marks the candidates that cleared
  the separate recommendation gate. **What to watch next** gives a
  conditional business case tied to available evidence.
- In **Market Overview**, choose a market and open **Why this recommendation** or
  **Why no candidate qualified**. The saved briefing lists the qualification
  checks, near misses, and available historical validation metrics. Model
  forecasts show their own reason and forecast date.
- In **Signals & Outcomes**, filter **Forecast Outcomes** by symbol and result.
  Pending means the outcome has yet to be verified. The baseline’s result
  compares the stock with its benchmark on matching completed dates. A positive
  stock return can still be an incorrect forecast of outperformance. Repeated
  forecasts for the same listing, model, horizon, and issue day are excluded.
- In **Stocks & Watchlist**, search for a company and select **Inspect**, then
  **Assess Verdict** for the chosen horizon. The verdict displays domain
  findings, disagreements, missing evidence, and invalidation when available.
- In **Market Monitor**, read the exchange-local bar interval and data session
  separately from the time APEX checked for data. Quotes are Yahoo Finance
  five-minute bars. Scanner research uses daily data.

Useful CLI checks from the repository root:

```bash
.venv/bin/python -m apex status
.venv/bin/python -m apex eval
.venv/bin/python -m apex decide-resolve -m US --horizon 20d --no-persist
.venv/bin/python -m apex briefing -m IN --from-db --no-persist
.venv/bin/python -m apex verdict RELIANCE -m IN
```

`eval` stores outcomes only when the full horizon has completed and stock and
benchmark prices exist for both matching dates. Today’s daily bar is excluded
until the next exchange-local day. The direction-model evaluation CLI reports
actual direction and benchmark-outperformance calibration separately.

### Check local Ollama

Open **Workers & System → Ollama · Local AI** to see the configured models,
reachability, and counts from the last news extraction batch. For the current
Linux session the local runtime is managed by the transient user unit
`apex-ollama.service` at `127.0.0.1:11434`.

```bash
systemctl --user status apex-ollama --no-pager
ollama list
```

For a new session without a running Ollama instance, start it with
`OLLAMA_HOST=127.0.0.1:11434 ollama serve` as the user who owns the installed
models. APEX uses the configured small model for relevant financial news and
optional CLI forecast narratives. Selected material news can receive a second
extraction pass when the configured large model is installed. The embedding
model setting is shown separately. Price calculations, model forecasts, and
recommendation qualification do not require Ollama. Historical forecast rows
without tracked feature dates remain visible with their numeric projections
suppressed in the overview.

## 0. One-time setup

```powershell
cd C:\Users\SI1107\fin\global-market-scanners
# .venv already exists; if not:
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# create the database (SQLite by default)
.\.venv\Scripts\python.exe -m apex init-db

# optional: copy .env.example -> .env and fill in what you need
#   OLLAMA_URL, APEX_LLM_SMALL/LARGE, FMP_API_KEY,
#   APEX_TELEGRAM_BOT_TOKEN / APEX_TELEGRAM_CHAT_ID
```

Nothing else is required — no paid APIs, no GPU. Optional pieces degrade
gracefully (no Ollama → AI features skip; no FMP key → US fundamentals
via yfinance only).

## 1. The three things you actually run

### A. Research one stock (CLI — instant answers)

```powershell
.\.venv\Scripts\python.exe -m apex valuation AAPL --model all
.\.venv\Scripts\python.exe -m apex screens AAPL -m us
.\.venv\Scripts\python.exe -m apex risk MSFT -m us
.\.venv\Scripts\python.exe -m apex forensics AAPL
.\.venv\Scripts\python.exe -m apex report AAPL --live
```

India: same commands with `-m india` (e.g. `RELIANCE`).

### B. The dashboard + API (browser UI)

```powershell
.\.venv\Scripts\python.exe -m apex api
# opens http://127.0.0.1:8700 — dashboard is the single HTML page
```

Useful endpoints (all GET unless noted):
`/api/overview` `/api/securities` `/api/scores` `/api/signals`
`/api/risk?symbol=AAPL` `/api/portfolio/compare?symbols=AAPL,MSFT`
`/api/factor-research?market=US` `/api/options/chain?symbol=AAPL`
`/api/data-quality?market=US` `/api/validate?symbol=MSFT`
`/api/ml/models` `/api/experiments` `/api/strategies`
`/api/pairs?symbol_a=MSFT&symbol_b=GOOGL&backtest=true`
`/api/sizing?symbols=AAPL,MSFT` `/api/pit-panel?coverage=true`
`/api/search?q=deflated+sharpe`
`POST /api/signals/ingest` — run a screener screen into Signals

### C. The always-on engine (background workers)

```powershell
.\.venv\Scripts\python.exe -m apex run            # scheduler, all workers
.\.venv\Scripts\python.exe -m apex run --workers market_data,news,signal_synthesis
.\.venv\Scripts\python.exe -m apex status         # worker health
.\.venv\Scripts\python.exe -m apex workers        # list workers + schedules
.\.venv\Scripts\python.exe -m apex worker <name> --once   # run one worker once
```

## 2. Quant / research commands

```powershell
# backtests (costs are market-aware now: IN ~12bps, US ~0.5bps per side)
.\.venv\Scripts\python.exe -m apex backtest --rule mom_12_1 -m US --limit 50
.\.venv\Scripts\python.exe -m apex backtest --rule tsmom -m IN
# rules: mom_12_1 sma200 buy_hold zscore_mr bollinger_mr rsi_rev
#        voladj_mom tsmom donchian dual_mom

# statistical validation of any ticker's returns
.\.venv\Scripts\python.exe -m apex validate MSFT --period 5y --trials 5

# portfolio construction comparison (8 schemes)
.\.venv\Scripts\python.exe -m apex portfolio -m US --symbols AAPL,MSFT,GOOGL

# stress test an equal-weight basket
.\.venv\Scripts\python.exe -m apex stress AAPL,MSFT,GOOGL --sims 2000

# pairs trading diagnostics (+ two-leg backtest with --backtest)
.\.venv\Scripts\python.exe -m apex pairs MSFT GOOGL --period 3y --backtest

# position-sizing rule comparison over stored OHLCV
.\.venv\Scripts\python.exe -m apex size -m US --symbols AAPL,MSFT --equity 100000 --top 5

# cross-sectional factor research
.\.venv\Scripts\python.exe -m apex factor-xsec -m US --limit 30

# Magic Formula (Greenblatt) screen — bounded universe run
.\.venv\Scripts\python.exe -m apex magic -m US --limit 40
.\.venv\Scripts\python.exe -m apex magic --symbols AAPL,MSFT,NVDA,JPM --top-frac 0.25

# point-in-time fundamentals panel (snapshot-history based)
.\.venv\Scripts\python.exe -m apex pit-panel --coverage
.\.venv\Scripts\python.exe -m apex pit-panel --as-of 2025-06-01 -m US

# keyword search across methodology/resources/documents/news
.\.venv\Scripts\python.exe -m apex search "deflated sharpe"
.\.venv\Scripts\python.exe -m apex search "magic formula" --limit 5

# ML eval harness / model registry (sklearn+xgboost+lightgbm installed)
.\.venv\Scripts\python.exe -m apex ml-models
.\.venv\Scripts\python.exe -m apex eval-models

# model zoo — 38 registered models, 6 families, benchmark-driven
.\.venv\Scripts\python.exe -m apex zoo-status            # runnable vs stubbed
.\.venv\Scripts\python.exe -m apex zoo-train rf_clf -m US --task C_outperform
.\.venv\Scripts\python.exe -m apex zoo-compare -m US --task C_outperform --limit 40
.\.venv\Scripts\python.exe -m apex zoo-registry          # lifecycle rows
# tasks: A_rank B_return C_outperform D_downside E_trend F_event
# zoo-compare auto-ranks by AUC (classification) or directional_acc/RMSE

# walk-forward / purged-CV evaluation — honest OOS, no future leakage
.\.venv\Scripts\python.exe -m apex wf-eval hgb_clf -m US --task C_outperform \
    --splitter walk_forward --train 500 --test 120 --splits 5
# splitters: walk_forward | rolling | purged_cv (embargo + label span)

# ensemble comparison — uniform / weighted / rank voting over members
.\.venv\Scripts\python.exe -m apex ensemble-eval -m US --task C_outperform \
    --models hgb_clf,rf_clf,lgbm_clf,et_clf --limit 40

# recommendation engine — ranked, explained, invalidation-aware picks
.\.venv\Scripts\python.exe -m apex recommend -m US --top 20 --limit 60
.\.venv\Scripts\python.exe -m apex recommend -m IN -m India --top 10
# output: per-pick ensemble score, per-member probabilities, price/ATR,
# latest fundamentals, upcoming catalysts, thesis, invalidation stop,
# and the models' own OOS validation badge

# automated alpha discovery — bounded zoo × task × feature-block search
.\.venv\Scripts\python.exe -m apex alpha-search -m US \
    --tasks C_outperform,A_rank --horizons 20d \
    --blocks all,momentum --max-evals 24
# screens contiguous-split, confirms survivors via walk-forward,
# applies binomial + multiple-testing correction; research leads only

# per-series statistical models — univariate dynamics, not panel
.\.venv\Scripts\python.exe -m apex stats-run MSFT -m US --model arima --horizon 20
.\.venv\Scripts\python.exe -m apex stats-run RELIANCE -m IN --model kalman
.\.venv\Scripts\python.exe -m apex stats-run AAPL --model garch --horizon 10
.\.venv\Scripts\python.exe -m apex stats-run AAPL --model egarch
.\.venv\Scripts\python.exe -m apex stats-run AAPL --model sarima
.\.venv\Scripts\python.exe -m apex stats-run AAPL --model hmm   # needs hmmlearn
# models: arima sarima garch egarch kalman hmm — honest baselines any
# panel model must beat; failures return {"error": ...}, never crash

# quantile return bands — distributional forecast (q05..q95), not a point
.\.venv\Scripts\python.exe -m apex quantile -m US --horizon 20d --limit 40
.\.venv\Scripts\python.exe -m apex quantile -m US --symbol AAPL --horizon 20d

# feature importance — permutation on held-out tail (+ native if exposed)
.\.venv\Scripts\python.exe -m apex zoo-importance hgb_clf -m US \
    --task C_outperform --limit 40 --repeats 5

# deep learning (torch 2.15 CPU installed) — same harness as trees
.\.venv\Scripts\python.exe -m apex zoo-train mlp -m US --task C_outperform
.\.venv\Scripts\python.exe -m apex zoo-train resmlp_clf -m US --task C_outperform
.\.venv\Scripts\python.exe -m apex zoo-train catboost_clf -m US --task C_outperform
# LSTM/seq models need --sequence 'len:feat1,feat2,...' (lag-major flatten)
.\.venv\Scripts\python.exe -m apex zoo-train lstm -m US --task C_outperform \
    --sequence "10:ret_1d,rv_21d,rvol_20d,dist_sma50,mom_12_1"
.\.venv\Scripts\python.exe -m apex wf-eval lstm -m US --task C_outperform \
    --sequence "10:ret_1d,rv_21d,rvol_20d,dist_sma50,mom_12_1" --splits 3

# GMM regime model (HMM alternative while hmmlearn lacks cp314 wheel)
.\.venv\Scripts\python.exe -m apex stats-run MSFT --model gmm

# foundation models — Chronos (installed) + TimesFM (installed)
.\.venv\Scripts\python.exe -m apex foundation-eval MSFT -m US \
    --horizon 10 --windows 3 --returns
.\.venv\Scripts\python.exe -m apex foundation-eval MSFT --model timesfm-2.5-200m \
    --horizon 10 --windows 2 --returns
# rolling-origin eval vs naive + drift baselines; first run downloads
# HF weights (~200MB); forecast != BUY signal

# canonical contracts — feature registry / experiment log / alpha lifecycle
.\.venv\Scripts\python.exe -m apex features-registry --register   # upsert defs
.\.venv\Scripts\python.exe -m apex features-registry              # list 35 feats
.\.venv\Scripts\python.exe -m apex model-runs --model hgb_clf     # experiment log
.\.venv\Scripts\python.exe -m apex alphas                         # alpha lifecycle
.\.venv\Scripts\python.exe -m apex alphas --advance <id> --to VALIDATING
# recommend/alpha-search auto-persist: stock_rankings,
# recommendation_snapshots, ensemble_predictions, alpha_candidates

# UNIFIED DECISION ENGINE — one UP/DOWN/NEUTRAL/ABSTAIN per security
# per horizon: OOF-stacked calibrated meta + quantile bands + cost bands
.\.venv\Scripts\python.exe -m apex decide -m US --horizon 20d --limit 40
.\.venv\Scripts\python.exe -m apex decide -m IN --horizon 60d --limit 30 \
    --up-p 0.65 --down-p 0.35
.\.venv\Scripts\python.exe -m apex decide -m US --horizon 5d --no-persist
# accountability: score immutable snapshots vs realized forward returns
.\.venv\Scripts\python.exe -m apex decide-resolve -m US --horizon 20d

# MODEL DRIFT — recent direction_evals vs trailing baseline (§9)
.\.venv\Scripts\python.exe -m apex drift -m US --horizon 20d
.\.venv\Scripts\python.exe -m apex drift -m US --recent 3 --baseline 10

# PRICE-HISTORY BACKFILL — deepen parquet store (audit priority #1)
# refetches full period & overwrites (auto_adjust vintages unsafe to mix)
.\.venv\Scripts\python.exe -m apex prices-backfill -m US --sleep 0.4
.\.venv\Scripts\python.exe -m apex prices-backfill -m IN --from-universe \
    --period 5y --batch-size 50 --sleep 2
.\.venv\Scripts\python.exe -m apex prices-backfill -m US --limit 20 \
    --min-bars 2000   # only files shallower than 2000 bars

# EXPLANATIONS — template for all rows; LLM narrative on top-N
.\.venv\Scripts\python.exe -m apex decide -m US --limit 30 \
    --explain 5 --no-persist        # template only
# drop --no-llm for Ollama narratives (needs local Ollama running)

# external source catalogue — 119 audited sources w/ status+licence
.\.venv\Scripts\python.exe -m apex source-status            # summary
.\.venv\Scripts\python.exe -m apex source-status --probe    # live checks
.\.venv\Scripts\python.exe -m apex source-status --key sec.companyfacts
.\.venv\Scripts\python.exe -m apex source-status --key nse.home

# ad-hoc alt-data pulls (all free/no-key, verified live)
.\.venv\Scripts\python.exe -m apex alt-fetch gdelt "Nifty OR Sensex"
.\.venv\Scripts\python.exe -m apex alt-fetch worldbank IN
.\.venv\Scripts\python.exe -m apex alt-fetch imf
.\.venv\Scripts\python.exe -m apex alt-fetch cftc
.\.venv\Scripts\python.exe -m apex alt-fetch openalex "asset pricing"
.\.venv\Scripts\python.exe -m apex alt-fetch secfacts 0000320193
# key-gated sources report honest needs_key errors (see SOURCE_STATUS.md)
# worker: python -m apex worker gdelt_news --once  (GDELT → NewsItem)

# INTELLIGENCE LAYER — orchestrated investigations + measured event stats
.\.venv\Scripts\python.exe -m apex investigate RELIANCE -k company
.\.venv\Scripts\python.exe -m apex investigate "order win" -k event -m IN
.\.venv\Scripts\python.exe -m apex evidence symbol RELIANCE --days 90
.\.venv\Scripts\python.exe -m apex evidence investigation <id>   # task trail
.\.venv\Scripts\python.exe -m apex event-stats -m IN --recompute
.\.venv\Scripts\python.exe -m apex event-stats -m US
.\.venv\Scripts\python.exe -m apex ablation -m IN --horizon 20d

# COLLECTIVE VERDICT — multi-domain research classification per security
.\.venv\Scripts\python.exe -m apex verdict RELIANCE -m IN --horizon swing
.\.venv\Scripts\python.exe -m apex verdict RELIANCE -m IN --latest
.\.venv\Scripts\python.exe -m apex verdict --summary -m IN
# API: GET /api/intelligence/verdict/{symbol}?assess=true
#      POST /api/intelligence/verdict/assess {"symbol","market","horizon"}

# P1 data breadth — govt tenders, ownership detail, deal-party classes
.\.venv\Scripts\python.exe -m apex worker govt_tenders --once
.\.venv\Scripts\python.exe -m apex worker ownership_in --once

# IR/newsroom source registry (per-company feeds → news_items)
.\.venv\Scripts\python.exe -m apex ir list
.\.venv\Scripts\python.exe -m apex ir add RELIANCE `
    https://www.ril.com/investors/investor-relations --kind html
.\.venv\Scripts\python.exe -m apex ir crawl -m IN     # = worker ir_pages
.\.venv\Scripts\python.exe -m apex ir toggle <source_id> --off
```

## 3. The screener bridge (secondary project, vendored)

The `screener/` directory inside this repo is a working copy of
`fin/screener`. It runs through the bridge or directly:

```powershell
# direct (fast only with a named universe — full universe is slow)
.\.venv\Scripts\python.exe -m screener screen -m us --universe sp500 -c ema -n 10 --csv

# through apex → stores hits as Signal rows
.\.venv\Scripts\python.exe -m apex api   # then:
#   POST /api/signals/ingest {"market":"us","criteria":"ema",
#                             "universe":"sp500","limit":20}
```

Available criteria names: `ema breakout momentum_12_1 near_52_high
relative_strength` and the full screener plugin set — see
`screener/screener/criteria/plugins/`.

## 4. Tests

```powershell
.\.venv\Scripts\python.exe -m pytest tests/apex -q     # 165 tests
cd ..\screener  # the OTHER project (fin/screener) uses uv:
cd C:\Users\SI1107\fin\screener
uv run pytest                                 # its own suite
```

## 5. Optional services

| Service | What it enables | Setup |
|---|---|---|
| Ollama | local LLM extraction/classification | install Ollama, `ollama pull qwen2.5:1.5b` etc.; set `OLLAMA_URL` |
| FMP_API_KEY | US fundamentals/insider data | free key from financialmodelingprep.com → `.env` |
| Telegram | alert push | create bot via @BotFather → token+chat id in `.env` |

## 6. Daily-driver cheat sheet

```powershell
# morning routine
python -m apex status            # are workers alive?
python -m apex api               # dashboard in browser
python -m apex run               # leave running in a 2nd terminal
```

Research loop: `report SYMBOL --live` → `screens SYMBOL` →
`valuation SYMBOL` → `risk SYMBOL` → save to watchlist via API.

## 7. If something breaks

- `status` shows dead workers → `worker <name> --once` to test it alone
- stale prices → `python -m apex worker market_data --once`
- screener screen hangs → always pass `--universe sp500` (or `nifty50`)
- DB issues → `python -m apex init-db` recreates schema (data dir: `data/`)
- full logs → `apex/logging.py` config; workers heartbeat in `status`
