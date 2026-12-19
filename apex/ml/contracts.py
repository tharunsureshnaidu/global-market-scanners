"""Canonical ML data contracts — persistence for the directive §3 schemas.

One module, five tables' worth of writers:

- ``feature_definitions`` — self-describing feature registry (§7);
  ``register_features()`` upserts every feature in
  ``features.ALL_FEATURES`` with block/formula/lookback/version.
- ``model_runs`` — experiment log (§10): hyperparams, windows, data
  version, seed, metrics. ``record_run()`` is called by evaluate/zoo
  paths; ``feature_set_version()`` pins the registry state.
- ``alpha_candidates`` / ``alpha_experiments`` — §12 lifecycle FSM:
  DISCOVERED -> VALIDATING -> APPROVED -> ACTIVE -> DECAYING -> RETIRED.
- ``stock_rankings`` + ``recommendation_snapshots`` — persisted daily
  rankings/product output (§19/§26), making recommendation history
  answerable.
- ``ensemble_predictions`` — per-member + combined scores (§11), the
  substrate for learned stacking (OOS member predictions only).

All writers are idempotent (upsert on natural keys) and never raise on
DB failure in library paths — callers get ``{"error": ...}`` dicts so a
snapshot write can't kill a recommendation run.
"""
from __future__ import annotations

import hashlib
from datetime import date
from typing import Any

from sqlalchemy import select
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from apex.db import SessionLocal
from apex.logging import get_logger
from apex.ml import features as feat_mod

log = get_logger("apex.ml.contracts")

FEATURE_SET_VERSION = "2"

# block assignment + formula docs for every feature in ALL_FEATURES.
# lookback in trading days; missing_policy applies at dataset build.
FEATURE_SPECS: dict[str, dict[str, Any]] = {
    # ---- price / momentum ----
    "ret_1d":   {"block": "price", "lookback": 1,
                 "formula": "close/close[-1]-1"},
    "ret_5d":   {"block": "price", "lookback": 5,
                 "formula": "close/close[-5]-1"},
    "ret_21d":  {"block": "price", "lookback": 21,
                 "formula": "close/close[-21]-1"},
    "ret_63d":  {"block": "price", "lookback": 63,
                 "formula": "close/close[-63]-1"},
    "ret_126d": {"block": "price", "lookback": 126,
                 "formula": "close/close[-126]-1"},
    "ret_252d": {"block": "price", "lookback": 252,
                 "formula": "close/close[-252]-1"},
    "mom_12_1": {"block": "price", "lookback": 252,
                 "formula": "ret over [t-252,t-21] (12-1 momentum)"},
    "dist_sma20": {"block": "price", "lookback": 20,
                   "formula": "close/sma20-1"},
    "dist_sma50": {"block": "price", "lookback": 50,
                   "formula": "close/sma50-1"},
    "dist_sma200": {"block": "price", "lookback": 200,
                    "formula": "close/sma200-1"},
    "breakout_52w": {"block": "price", "lookback": 252,
                     "formula": "close/max(high,252)-1"},
    "drawdown_52w": {"block": "price", "lookback": 252,
                     "formula": "close/max(close,252)-1 (<=0)"},
    "gap_pct": {"block": "price", "lookback": 1,
                "formula": "open/prev_close-1"},
    "ma_cross_50_200": {"block": "price", "lookback": 200,
                        "formula": "sma50/sma200-1"},
    "mom_accel_21": {"block": "price", "lookback": 42,
                     "formula": "ret_21d - ret_21d[-21]"},
    "price_efficiency_20": {"block": "price", "lookback": 20,
                            "formula": "|close-close[-20]| / sum|dclose|,20"},
    "reversal_5d": {"block": "price", "lookback": 5,
                    "formula": "-ret_5d"},
    "vol_adj_mom_63": {"block": "price", "lookback": 63,
                       "formula": "ret_63d / rv_63d"},
    # ---- volatility / risk ----
    "rv_5d": {"block": "volatility", "lookback": 5,
              "formula": "std(log returns,5)*sqrt(252)"},
    "rv_21d": {"block": "volatility", "lookback": 21,
               "formula": "std(log returns,21)*sqrt(252)"},
    "rv_63d": {"block": "volatility", "lookback": 63,
               "formula": "std(log returns,63)*sqrt(252)"},
    "atr_pct": {"block": "volatility", "lookback": 14,
                "formula": "ATR14/close"},
    "vol_of_vol": {"block": "volatility", "lookback": 84,
                   "formula": "std(rv_21d,63)"},
    "vol_contraction": {"block": "volatility", "lookback": 63,
                        "formula": "rv_5d/rv_63d"},
    "parkinson_21": {"block": "volatility", "lookback": 21,
                     "formula": "sqrt(mean(ln(H/L)^2)/(4ln2))*sqrt(252)"},
    "gk_21": {"block": "volatility", "lookback": 21,
              "formula": "Garman-Klass vol estimator*sqrt(252)"},
    "downside_dev_21": {"block": "volatility", "lookback": 21,
                        "formula": "std(neg returns,21)*sqrt(252)"},
    "skew_63": {"block": "volatility", "lookback": 63,
                "formula": "skew(daily returns,63)"},
    "kurt_63": {"block": "volatility", "lookback": 63,
                "formula": "kurtosis(daily returns,63)"},
    "es_5pct_63": {"block": "volatility", "lookback": 63,
                   "formula": "mean(worst 5% daily ret,63)*sqrt(252)"},
    "max_dd_63": {"block": "volatility", "lookback": 63,
                  "formula": "min(close/rollmax(close,63)-1,63)"},
    # ---- volume / liquidity ----
    "rvol_20d": {"block": "volume", "lookback": 20,
                 "formula": "volume/mean(volume,20)"},
    "dollar_vol_20d": {"block": "volume", "lookback": 20,
                       "formula": "mean(close*volume,20)"},
    "vol_trend_20d": {"block": "volume", "lookback": 40,
                      "formula": "sma(volume,20)/sma(volume,20)[-20]-1"},
    "amihud_20d": {"block": "volume", "lookback": 20,
                   "formula": "mean(|ret|/dollar_vol,20)*1e9"},
    "ad_slope_20": {"block": "volume", "lookback": 20,
                    "formula": "Chaikin A/D diff(20)/sum(dollar_vol,20)"},
    "vol_price_corr_20": {"block": "volume", "lookback": 20,
                          "formula": "corr(ret, volume pct_change,20)"},
    # ---- technical (delegates to analysis/technical.py) ----
    "rsi_14": {"block": "technical", "lookback": 14,
               "formula": "RSI(14)/100"},
    "macd_hist_pct": {"block": "technical", "lookback": 35,
                      "formula": "(macd line - signal)/close"},
    "adx_14": {"block": "technical", "lookback": 28,
               "formula": "ADX(14)/100"},
    "bb_pct_20": {"block": "technical", "lookback": 20,
                  "formula": "(close-lowerBB)/(upperBB-lowerBB)"},
    "stoch_k_14": {"block": "technical", "lookback": 14,
                   "formula": "stochastic %K(14)/100"},
    "donchian_pos_20": {"block": "technical", "lookback": 20,
                        "formula": "(close-low20)/(high20-low20)"},
    # ---- fundamental (latest PIT snapshot joined on date) ----
    "pe_ratio": {"block": "fundamental", "lookback": 0,
                 "formula": "snapshot pe_ratio"},
    "pb_ratio": {"block": "fundamental", "lookback": 0,
                 "formula": "snapshot pb_ratio"},
    "ev_ebitda": {"block": "fundamental", "lookback": 0,
                  "formula": "snapshot ev_ebitda"},
    "roe": {"block": "fundamental", "lookback": 0,
            "formula": "snapshot roe"},
    "profit_margin": {"block": "fundamental", "lookback": 0,
                      "formula": "snapshot profit_margin"},
    "revenue_growth": {"block": "fundamental", "lookback": 0,
                       "formula": "snapshot revenue_growth"},
    "earnings_growth": {"block": "fundamental", "lookback": 0,
                        "formula": "snapshot earnings_growth"},
    "debt_equity": {"block": "fundamental", "lookback": 0,
                    "formula": "snapshot debt_equity"},
    "fcf": {"block": "fundamental", "lookback": 0,
            "formula": "snapshot fcf"},
    "dividend_yield": {"block": "fundamental", "lookback": 0,
                       "formula": "snapshot dividend_yield"},
    "beta": {"block": "fundamental", "lookback": 0,
             "formula": "snapshot beta vs benchmark"},
}

ALPHA_TRANSITIONS: dict[str, set[str]] = {
    "DISCOVERED": {"VALIDATING", "RETIRED"},
    "VALIDATING": {"APPROVED", "RETIRED", "DISCOVERED"},
    "APPROVED": {"ACTIVE", "RETIRED", "DECAYING"},
    "ACTIVE": {"DECAYING", "RETIRED"},
    "DECAYING": {"RETIRED", "ACTIVE"},  # re-activation needs re-validation
    "RETIRED": set(),  # terminal
}


def _session():
    return SessionLocal()


# ------------------------------------------------------- feature registry

def register_features(session=None) -> dict[str, Any]:
    """Upsert all ALL_FEATURES into feature_definitions. Idempotent."""
    from apex.models import FeatureDefinition

    own = session is None
    s = session or _session()
    try:
        n = 0
        for name in feat_mod.ALL_FEATURES:
            spec = FEATURE_SPECS.get(name, {})
            row = s.get(FeatureDefinition, name)
            if row is None:
                row = FeatureDefinition(name=name)
                s.add(row)
            row.block = spec.get("block", "price")
            row.formula = spec.get("formula", "")
            row.lookback_days = int(spec.get("lookback", 0))
            row.missing_policy = "median"
            row.version = FEATURE_SET_VERSION
            row.unit_test = "tests/apex/test_zoo.py"
            n += 1
        if own:
            s.commit()
        return {"registered": n, "version": FEATURE_SET_VERSION}
    except Exception as exc:  # noqa: BLE001
        if own:
            s.rollback()
        return {"error": str(exc)[:200]}
    finally:
        if own:
            s.close()


def feature_set_version() -> str:
    """Content hash of the current feature set — pins experiments."""
    payload = "|".join(sorted(feat_mod.ALL_FEATURES))
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


# ------------------------------------------------------------- model runs

def record_run(*, model_name: str, task: str = "", kind: str = "",
               horizon: str = "", features: list[str] | None = None,
               hyperparams: dict | None = None,
               train_window: dict | None = None,
               val_window: dict | None = None,
               test_window: dict | None = None,
               universe: str = "", benchmark: str = "",
               data_version: str = "", seed: int | None = None,
               metrics: dict | None = None, status: str = "completed",
               artifact_path: str = "", notes: str = "",
               session=None) -> dict[str, Any]:
    """Append a ModelRun row. Returns {"run_id": ...} or {"error": ...}."""
    from apex.models import ModelRun

    own = session is None
    s = session or _session()
    try:
        run = ModelRun(
            model_name=model_name, task=task, kind=kind, horizon=horizon,
            features=list(features or []),
            feature_set_version=feature_set_version(),
            hyperparams=dict(hyperparams or {}),
            train_window=dict(train_window or {}),
            val_window=dict(val_window or {}),
            test_window=dict(test_window or {}),
            universe=universe, benchmark=benchmark,
            data_version=data_version or feature_set_version(),
            seed=seed, metrics=dict(metrics or {}), status=status,
            artifact_path=artifact_path, notes=notes)
        s.add(run)
        if own:
            s.commit()
        return {"run_id": run.run_id}
    except Exception as exc:  # noqa: BLE001
        if own:
            s.rollback()
        return {"error": str(exc)[:200]}
    finally:
        if own:
            s.close()


# ------------------------------------------------------------- alpha FSM

def upsert_alpha(*, name: str, definition: dict, source: str = "manual",
                 market: str = "", task: str = "", rationale: str = "",
                 metrics: dict | None = None, session=None
                 ) -> dict[str, Any]:
    """Register a candidate at DISCOVERED (or return existing by name)."""
    from apex.models import AlphaCandidate

    own = session is None
    s = session or _session()
    try:
        row = s.execute(select(AlphaCandidate).where(
            AlphaCandidate.name == name)).scalar_one_or_none()
        if row is None:
            row = AlphaCandidate(name=name, definition=definition,
                                 source=source, market=market, task=task,
                                 rationale=rationale,
                                 metrics=dict(metrics or {}))
            s.add(row)
            s.flush()
        if own:
            s.commit()
        return {"candidate_id": row.candidate_id, "status": row.status}
    except Exception as exc:  # noqa: BLE001
        if own:
            s.rollback()
        return {"error": str(exc)[:200]}
    finally:
        if own:
            s.close()


def advance_alpha(candidate_id: str, to_status: str, *,
                  metrics: dict | None = None, notes: str = "",
                  method: str = "", period: dict | None = None,
                  passed: bool | None = None, run_id: str = "",
                  session=None) -> dict[str, Any]:
    """FSM transition + append an AlphaExperiment audit row.

    Rejects illegal transitions; RETIRED is terminal. Returns the new
    status or an error dict.
    """
    from apex.models import AlphaCandidate, AlphaExperiment

    if to_status not in ALPHA_TRANSITIONS:
        return {"error": f"unknown status {to_status!r}"}
    own = session is None
    s = session or _session()
    try:
        row = s.get(AlphaCandidate, candidate_id)
        if row is None:
            return {"error": f"no candidate {candidate_id}"}
        allowed = ALPHA_TRANSITIONS.get(row.status, set())
        if to_status not in allowed:
            return {"error": f"illegal transition {row.status} -> "
                             f"{to_status} (allowed: {sorted(allowed)})"}
        row.status = to_status
        if metrics is not None:
            row.metrics = dict(metrics)
        s.add(AlphaExperiment(
            candidate_id=candidate_id, method=method,
            period=dict(period or {}), metrics=dict(metrics or {}),
            passed=passed, notes=notes, run_id=run_id))
        if own:
            s.commit()
        return {"candidate_id": candidate_id, "status": to_status}
    except Exception as exc:  # noqa: BLE001
        if own:
            s.rollback()
        return {"error": str(exc)[:200]}
    finally:
        if own:
            s.close()


# ------------------------------------------------- rankings & snapshots

def snapshot_rankings(recommendation: dict[str, Any], *,
                      as_of: date | None = None,
                      session=None) -> dict[str, Any]:
    """Persist StockRanking rows from a recommend_market() payload."""
    from apex.models import StockRanking

    picks = recommendation.get("recommendations") or []
    if not picks:
        return {"error": "no recommendations in payload"}
    market = recommendation.get("market", "")
    task = recommendation.get("task", "")
    horizon = recommendation.get("horizon", "")
    day = as_of or date.today()
    ens_meta = recommendation.get("ensemble") or {}
    model_ver = ",".join(ens_meta.get("members") or [])[:120]

    own = session is None
    s = session or _session()
    try:
        n = 0
        for i, p in enumerate(picks):
            key = dict(as_of_date=day, market=market,
                       symbol=p.get("symbol", ""), task=task,
                       horizon=horizon)
            row = s.execute(select(StockRanking).where(
                StockRanking.as_of_date == key["as_of_date"],
                StockRanking.market == market,
                StockRanking.symbol == key["symbol"],
                StockRanking.task == task,
                StockRanking.horizon == horizon)).scalar_one_or_none()
            if row is None:
                row = StockRanking(**key)
                s.add(row)
            row.rank = p.get("rank", i + 1)
            row.score = p.get("score")
            row.expected_return = p.get("expected_return")
            row.p_outperform = p.get("p_outperform", p.get("score"))
            row.model_agreement = p.get("agreement")
            row.regime = str(p.get("regime") or recommendation.get("regime") or "")
            row.model_version = model_ver
            row.n_scored = ens_meta.get("n_scored", 0)
            sec_id = _security_id(s, market, p.get("symbol", ""))
            if sec_id:
                row.security_id = sec_id
            n += 1
        if own:
            s.commit()
        return {"snapshotted": n, "as_of": str(day)}
    except Exception as exc:  # noqa: BLE001
        if own:
            s.rollback()
        return {"error": str(exc)[:200]}
    finally:
        if own:
            s.close()


def snapshot_recommendation(recommendation: dict[str, Any], *,
                            as_of: date | None = None,
                            session=None) -> dict[str, Any]:
    """Append a RecommendationSnapshot row (full payload, append-only)."""
    from apex.models import RecommendationSnapshot

    if "recommendations" not in recommendation:
        return {"error": "not a recommend_market payload"}
    own = session is None
    s = session or _session()
    try:
        snap = RecommendationSnapshot(
            as_of_date=as_of or date.today(),
            market=recommendation.get("market", ""),
            task=recommendation.get("task", ""),
            horizon=recommendation.get("horizon", ""),
            top_n=len(recommendation.get("recommendations") or []),
            payload=recommendation,
            model_versions=recommendation.get("ensemble") or {},
            validation_summary=recommendation.get("validation") or {})
        s.add(snap)
        if own:
            s.commit()
        return {"snapshot_id": snap.snapshot_id,
                "as_of": str(snap.as_of_date)}
    except Exception as exc:  # noqa: BLE001
        if own:
            s.rollback()
        return {"error": str(exc)[:200]}
    finally:
        if own:
            s.close()


def record_ensemble_predictions(pred_rows: list[dict[str, Any]], *,
                                as_of: date | None = None,
                                session=None) -> dict[str, Any]:
    """Upsert EnsemblePrediction rows (member + __ensemble__ scores)."""
    from apex.models import EnsemblePrediction

    if not pred_rows:
        return {"error": "no rows"}
    day = as_of or date.today()
    own = session is None
    s = session or _session()
    try:
        n = 0
        for r in pred_rows:
            stmt = sqlite_insert(EnsemblePrediction).values(
                as_of_date=day, market=r["market"], symbol=r["symbol"],
                task=r.get("task", ""), horizon=r.get("horizon", ""),
                model_name=r["model_name"], score=r.get("score"),
                proba=r.get("proba"), rule=r.get("rule", ""))
            # portable upsert: sqlite ON CONFLICT; fall back to check-then-add
            try:
                s.execute(stmt.on_conflict_do_update(
                    constraint="uq_enspred_key",
                    set_={"score": stmt.excluded.score,
                          "proba": stmt.excluded.proba,
                          "rule": stmt.excluded.rule}))
            except Exception:  # noqa: BLE001 — non-sqlite dialect
                exists = s.execute(select(EnsemblePrediction).where(
                    EnsemblePrediction.as_of_date == day,
                    EnsemblePrediction.market == r["market"],
                    EnsemblePrediction.symbol == r["symbol"],
                    EnsemblePrediction.task == r.get("task", ""),
                    EnsemblePrediction.horizon == r.get("horizon", ""),
                    EnsemblePrediction.model_name == r["model_name"]
                )).scalar_one_or_none()
                if exists:
                    exists.score = r.get("score")
                    exists.proba = r.get("proba")
                else:
                    s.add(EnsemblePrediction(
                        as_of_date=day, market=r["market"],
                        symbol=r["symbol"], task=r.get("task", ""),
                        horizon=r.get("horizon", ""),
                        model_name=r["model_name"], score=r.get("score"),
                        proba=r.get("proba"), rule=r.get("rule", "")))
            n += 1
        if own:
            s.commit()
        return {"upserted": n, "as_of": str(day)}
    except Exception as exc:  # noqa: BLE001
        if own:
            s.rollback()
        return {"error": str(exc)[:200]}
    finally:
        if own:
            s.close()


def snapshot_decisions(decision_payload: dict[str, Any], *,
                       as_of: date | None = None,
                       session=None) -> dict[str, Any]:
    """Append immutable DirectionPrediction rows from decide_market().

    Idempotent per (as_of_date, market, symbol, horizon) — a second run
    on the same day with the same key refreshes mutable fields only via
    the natural-key check below (insert-if-absent keeps snapshots
    truly immutable once written).
    """
    from apex.models import DirectionPrediction

    decisions = decision_payload.get("decisions") or []
    if not decisions:
        return {"error": "no decisions in payload"}
    day = as_of or date.today()
    market = decision_payload.get("market", "")
    horizon = decision_payload.get("horizon", "")
    meta_coef = (decision_payload.get("meta") or {}).get("coef") or {}
    members = (decision_payload.get("meta") or {}).get("members") or []

    own = session is None
    s = session or _session()
    try:
        n = 0
        skipped = 0
        for d in decisions:
            exists = s.execute(select(DirectionPrediction).where(
                DirectionPrediction.as_of_date == day,
                DirectionPrediction.market == market,
                DirectionPrediction.symbol == d.get("symbol", ""),
                DirectionPrediction.horizon == horizon)
            ).scalar_one_or_none()
            if exists is not None:
                skipped += 1
                continue  # immutable: never overwrite a snapshot
            row = DirectionPrediction(
                as_of_date=day, market=market,
                symbol=d.get("symbol", ""), horizon=horizon,
                direction=d.get("direction", ""),
                direction_reason=(d.get("direction_reason") or "")[:300],
                p_up=d.get("p_up"), p_down=d.get("p_down"),
                p_neutral=d.get("p_neutral"),
                p_outperform=d.get("p_outperform"),
                expected_return=d.get("expected_return"),
                expected_excess_return=d.get("expected_excess_return"),
                uncertainty=d.get("uncertainty"),
                member_spread=d.get("member_spread"),
                n_members=int(d.get("n_members") or 0),
                regime=d.get("regime", ""),
                supporting_families=d.get("supporting_families") or [],
                contradicting_families=d.get(
                    "contradicting_families") or [],
                abstain_reasons=d.get("abstain_reasons") or [],
                evidence=d.get("evidence") or {},
                meta_coef=meta_coef,
                model_versions={
                    "meta": "logistic_oof_v1",
                    "members": members})
            sec_id = _security_id(s, market, d.get("symbol", ""))
            if sec_id:
                row.security_id = sec_id
            s.add(row)
            n += 1
        if own:
            s.commit()
        return {"snapshotted": n, "skipped_existing": skipped,
                "as_of": str(day)}
    except Exception as exc:  # noqa: BLE001
        if own:
            s.rollback()
        return {"error": str(exc)[:200]}
    finally:
        if own:
            s.close()


def record_direction_eval(eval_payload: dict[str, Any], *,
                          session=None) -> dict[str, Any]:
    """Upsert one DirectionEval row per (as_of, market, horizon)."""
    from apex.models import DirectionEval

    metrics = eval_payload.get("metrics") or {}
    if not metrics or "error" in metrics:
        return {"error": "no metrics in eval payload"}
    n_res = int(eval_payload.get("n_resolved") or 0)
    if n_res == 0:
        return {"skipped": "nothing resolved yet"}

    own = session is None
    s = session or _session()
    try:
        # key on the snapshot date being resolved, not today
        as_of_raw = eval_payload.get("as_of")
        try:
            day = date.fromisoformat(str(as_of_raw)[:10]) \
                if as_of_raw else date.today()
        except ValueError:
            day = date.today()
        row = s.execute(select(DirectionEval).where(
            DirectionEval.market == eval_payload.get("market", ""),
            DirectionEval.horizon == eval_payload.get("horizon", ""),
            DirectionEval.as_of_date == day)).scalar_one_or_none()
        if row is None:
            row = DirectionEval(
                as_of_date=day, market=eval_payload.get("market", ""),
                horizon=eval_payload.get("horizon", ""))
            s.add(row)
        row.n_predictions = int(eval_payload.get("n_resolved") or 0)
        row.n_resolved = n_res
        row.metrics = metrics
        if own:
            s.commit()
        return {"eval_id": row.eval_id, "as_of": str(day)}
    except Exception as exc:  # noqa: BLE001
        if own:
            s.rollback()
        return {"error": str(exc)[:200]}
    finally:
        if own:
            s.close()


def _security_id(session, market: str, symbol: str) -> str | None:
    from apex.models import Security
    country = "IN" if market.upper() == "IN" else "US"
    sym = (symbol or "").strip().upper().split(".")[0]
    if not sym:
        return None
    row = session.execute(select(Security).where(
        Security.country == country, Security.symbol == sym)
    ).scalars().first()
    return row.security_id if row else None


__all__ = [
    "register_features", "feature_set_version", "FEATURE_SPECS",
    "ALPHA_TRANSITIONS", "record_run", "upsert_alpha", "advance_alpha",
    "snapshot_rankings", "snapshot_recommendation",
    "record_ensemble_predictions", "snapshot_decisions",
    "record_direction_eval",
]
