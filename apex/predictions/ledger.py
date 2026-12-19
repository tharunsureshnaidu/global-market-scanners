"""Prediction ledger — record point-in-time predictions, evaluate at horizon.

Rules enforced here:
- A prediction stores everything knowable at creation time (features, signal,
  regime, assumptions, invalidation). Outcomes are written once, later.
- Evaluation matches completed market sessions after the forecast was issued.
- Horizons map to trading days; resolution uses the price store's calendar.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from math import isfinite
from zoneinfo import ZoneInfo
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import String, cast, func, select

from apex.analysis import prices as price_store
from apex.core.markets import MARKETS
from apex.db import SessionLocal
from apex.logging import get_logger
from apex.models import (
    Prediction,
    PredictionOutcome,
    PredictionStatus,
    Security,
)

log = get_logger("apex.predictions.ledger")

HORIZON_DAYS = {
    "1d": 1,
    "5d": 5,
    "10-20d": 15,
    "30-60d": 45,
    "90-120d": 105,
    "long": 252,
}

BENCHMARK = {"IN": "^NSEI", "US": "SPY"}
OUTCOME_METHOD = "matched_sessions_v2"
BASELINE = "baseline_composite_v1"


def forecast_target(model_name: str) -> str:
    return "benchmark_outperformance" if model_name == BASELINE else "price_direction"


def forecast_hit(pred: Prediction, actual: float, excess: float | None) -> bool | None:
    if forecast_target(pred.model_name) == "benchmark_outperformance":
        if pred.probability is None or pred.probability == 0.5 or excess is None:
            return None
        return excess > 0 if pred.probability > 0.5 else excess <= 0
    if pred.expected_return is not None and pred.expected_return != 0:
        return actual > 0 if pred.expected_return > 0 else actual < 0
    if pred.probability is not None and pred.probability != 0.5:
        return actual > 0 if pred.probability > 0.5 else actual < 0
    return None



def issuance_day():
    return func.coalesce(Prediction.entry_assumptions["issued_on"].as_string(),
                         cast(func.date(Prediction.created_at), String))


def daily_prediction_rank():
    """Keep the first forecast per listing, model, horizon and issue day."""
    rank = func.row_number().over(
        partition_by=(Prediction.security_id, Prediction.model_name, Prediction.horizon,
                      issuance_day()),
        order_by=(Prediction.created_at, Prediction.prediction_id),
    ).label("daily_rank")
    return select(Prediction.prediction_id, rank).subquery()


def create_prediction(
    security_id: str,
    model_name: str,
    horizon: str,
    *,
    features: dict[str, Any] | None = None,
    signal: dict[str, Any] | None = None,
    regime: str | None = None,
    expected_return: float | None = None,
    probability: float | None = None,
    uncertainty: float | None = None,
    entry_assumptions: dict[str, Any] | None = None,
    invalidation: dict[str, Any] | None = None,
    model_version: str = "v1",
    as_of: date | None = None,
) -> Prediction:
    as_of = as_of or date.today()
    days = HORIZON_DAYS.get(horizon, 45)
    with SessionLocal() as s:
        p = Prediction(
            security_id=security_id,
            model_name=model_name,
            model_version=model_version,
            horizon=horizon,
            created_at=datetime.now(timezone.utc).replace(tzinfo=None),
            resolve_by=as_of + timedelta(days=days * 7 // 5 + 7),  # ~trading days
            features=features or {},
            signal=signal or {},
            regime=regime,
            expected_return=expected_return,
            probability=probability,
            uncertainty=uncertainty,
            entry_assumptions={**(entry_assumptions or {}), "issued_on": as_of.isoformat()},
            invalidation=invalidation or {},
            status=PredictionStatus.PENDING,
        )
        s.add(p)
        s.commit()
        return p


def _forward_return(country: str, yf_symbol: str, entry_date, exit_date) -> float | None:
    df = price_store.load(country, yf_symbol)
    if df.empty:
        return None
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()
    entry = df[df["date"] >= pd.Timestamp(entry_date)]
    if entry.empty:
        return None
    e_price = float(entry["close"].iloc[0])
    window = df[df["date"] <= pd.Timestamp(exit_date)]
    if window.empty or e_price == 0:
        return None
    x_price = float(window["close"].iloc[-1])
    return x_price / e_price - 1


def _close_series(country: str, ticker: str) -> pd.Series:
    frame = price_store.load(country, ticker)
    if frame.empty:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    frame = frame.drop_duplicates("date", keep="last").set_index("date").sort_index()
    return frame["close"].astype(float)


def session_window(benchmark: pd.Series, issued_on: date, days: int,
                   before: date) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    """Use the first post-issuance close, then hold for exactly days sessions."""
    sessions = benchmark.loc[(benchmark.index > pd.Timestamp(issued_on))
                             & (benchmark.index < pd.Timestamp(before))]
    if len(sessions) <= days:
        return None
    return sessions.index[0], sessions.index[days]


def return_between(closes: pd.Series, entry: pd.Timestamp, exit: pd.Timestamp) -> float | None:
    opening, closing = closes.get(entry), closes.get(exit)
    if (opening is None or closing is None or not isfinite(opening)
            or not isfinite(closing) or opening <= 0 or closing <= 0):
        return None
    return float(closing / opening - 1)


def resolve_due(as_of: date | None = None) -> dict[str, int]:
    """Resolve only when the complete window and matching stock bars exist."""
    stats = {"evaluated": 0, "void": 0, "pending": 0, "awaiting_data": 0}
    ranked = daily_prediction_rank()
    with SessionLocal() as s:
        preds = s.execute(
            select(Prediction, Security)
            .join(Security, Prediction.security_id == Security.security_id)
            .join(ranked, ranked.c.prediction_id == Prediction.prediction_id)
            .where(Prediction.status == PredictionStatus.PENDING, ranked.c.daily_rank == 1)
        ).all()
        benchmarks = {country: _close_series(country, BENCHMARK[country])
                      for country in {sec.country for _, sec in preds} if country in BENCHMARK}
        for pred, sec in preds:
            adapter = MARKETS.get(sec.country)
            if adapter is None:
                stats["awaiting_data"] += 1
                continue
            cutoff = as_of or datetime.now(ZoneInfo(adapter.timezone)).date()
            anchor = (pred.entry_assumptions or {}).get("issued_on")
            issued_on = date.fromisoformat(anchor) if anchor else pred.created_at.date()
            days = HORIZON_DAYS.get(pred.horizon)
            window = session_window(benchmarks[sec.country], issued_on, days, cutoff) if days else None
            if window is None:
                stats["pending"] += 1
                continue
            entry, exit = window
            actual = return_between(_close_series(sec.country, sec.yf_symbol), entry, exit)
            bench = return_between(benchmarks[sec.country], entry, exit)
            if actual is None or bench is None:
                stats["awaiting_data"] += 1
                continue
            excess = actual - bench
            s.add(PredictionOutcome(
                prediction_id=pred.prediction_id, actual_return=actual,
                benchmark_return=bench, excess_return=excess,
                hit=forecast_hit(pred, actual, excess),
                notes=f"{OUTCOME_METHOD} {entry.date()} {exit.date()}",
            ))
            pred.status = PredictionStatus.EVALUATED
            stats["evaluated"] += 1
        s.commit()
    return stats


def ledger_metrics(market: str | None = None, symbol: str | None = None) -> dict[str, Any]:
    """Summarize status and validated results, with calibration by target."""
    ranked = daily_prediction_rank()
    with SessionLocal() as s:
        query = select(Prediction.status, func.count()).join(
            Security, Prediction.security_id == Security.security_id
        ).join(ranked, ranked.c.prediction_id == Prediction.prediction_id).where(
            ranked.c.daily_rank == 1
        ).group_by(Prediction.status)
        duplicates = select(func.count()).select_from(Prediction).join(
            Security, Prediction.security_id == Security.security_id
        ).join(ranked, ranked.c.prediction_id == Prediction.prediction_id).where(ranked.c.daily_rank > 1)
        verified = select(Prediction, PredictionOutcome).join(
            PredictionOutcome, Prediction.prediction_id == PredictionOutcome.prediction_id
        ).join(Security, Prediction.security_id == Security.security_id).join(
            ranked, ranked.c.prediction_id == Prediction.prediction_id
        ).where(
            ranked.c.daily_rank == 1, Prediction.status == PredictionStatus.EVALUATED,
            PredictionOutcome.notes.startswith(OUTCOME_METHOD + " "),
        )
        if market:
            query = query.where(Security.country == market)
            verified = verified.where(Security.country == market)
            duplicates = duplicates.where(Security.country == market)
        if symbol:
            query = query.where(Security.symbol == symbol.strip().upper())
            verified = verified.where(Security.symbol == symbol.strip().upper())
            duplicates = duplicates.where(Security.symbol == symbol.strip().upper())
        states = {k.value: v for k, v in s.execute(query)}
        rows = s.execute(verified).all()
        duplicate_count = s.scalar(duplicates)
    hits = [o.hit for _, o in rows if o.hit is not None]
    result = {
        "n": len(rows), "pending": states.get("pending", 0), "void": states.get("void", 0),
        "duplicates": duplicate_count,
        "legacy_evaluated": states.get("evaluated", 0) - len(rows),
        "hits": sum(hits), "misses": len(hits) - sum(hits),
        "hit_rate": float(np.mean(hits)) if hits else None,
        "mean_return": float(np.mean([o.actual_return for _, o in rows])) if rows else None,
        "median_return": float(np.median([o.actual_return for _, o in rows])) if rows else None,
        "win_rate": float(np.mean([o.actual_return > 0 for _, o in rows])) if rows else None,
        "mean_excess": float(np.mean([o.excess_return for _, o in rows])) if rows else None,
        "by_target": {},
    }
    for target in ("benchmark_outperformance", "price_direction"):
        pairs = [(p.probability, o.excess_return if target == "benchmark_outperformance"
                  else o.actual_return) for p, o in rows
                 if forecast_target(p.model_name) == target and p.probability is not None]
        if pairs:
            result["by_target"][target] = {
                "n": len(pairs),
                "brier_score": float(np.mean([(p - (ret > 0)) ** 2 for p, ret in pairs])),
            }
    return result
