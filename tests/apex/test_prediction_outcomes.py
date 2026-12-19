from datetime import date, datetime

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from apex.api import main
from apex.models import Base, Prediction, PredictionOutcome, RecommendationSnapshot, Security
from apex.predictions import ledger
from apex.research import decisions


def test_baseline_outcomes_compare_with_benchmark_after_maturity(monkeypatch):
    engine = create_engine("sqlite://", poolclass=StaticPool,
                           connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    sessions = sessionmaker(bind=engine, expire_on_commit=False)
    monkeypatch.setattr(main, "SessionLocal", sessions)
    monkeypatch.setattr(ledger, "SessionLocal", sessions)

    index = pd.DatetimeIndex(["2025-01-02", "2025-01-03", "2025-01-06"])
    frames = {
        "SPY": pd.Series([100., 110., 120.], index=index),
        "HIT": pd.Series([100., 115., 130.], index=index),
        "MISS": pd.Series([100., 101., 130.], index=index),
        "MISSING": pd.Series([100., 130.], index=index[[0, 2]]),
    }
    monkeypatch.setattr(ledger, "_close_series", lambda market, ticker: frames[ticker])
    with sessions.begin() as s:
        for symbol in ("HIT", "MISS", "MISSING", "LEGACY"):
            s.add(Security(security_id=symbol, symbol=symbol, name=symbol,
                           country="US", exchange="NYSE", provider_refs={"yfinance": symbol}))
            s.add(Prediction(
                prediction_id=symbol, security_id=symbol, model_name=ledger.BASELINE,
                horizon="1d", probability=.7, expected_return=.02,
                created_at=datetime(2025, 1, 1), resolve_by=date(2025, 1, 30),
                status="evaluated" if symbol == "LEGACY" else "pending",
            ))
        s.add(Prediction(
            prediction_id="DUPLICATE", security_id="MISS", model_name=ledger.BASELINE,
            horizon="1d", probability=.3, created_at=datetime(2025, 1, 1, 12),
            resolve_by=date(2025, 1, 30), status="pending",
        ))
        s.add(PredictionOutcome(prediction_id="LEGACY", actual_return=.1, hit=True))
    assert ledger.resolve_due(date(2025, 1, 3))["evaluated"] == 0
    assert ledger.resolve_due(date(2025, 1, 6))["evaluated"] == 2
    assert ledger.resolve_due(date(2025, 1, 7))["evaluated"] == 0

    with TestClient(main.app) as client:
        metrics = client.get("/api/predictions/metrics?country=US").json()
        assert (metrics["n"], metrics["hits"], metrics["misses"], metrics["pending"],
                metrics["legacy_evaluated"]) == (2, 1, 1, 1, 1)
        assert metrics["duplicates"] == 1
        miss, = client.get("/api/predictions?country=US&outcome=miss").json()
        assert miss["symbol"] == "MISS" and miss["actual_return"] > 0
        assert miss["benchmark_return"] == pytest.approx(.10)
        assert miss["excess_return"] == pytest.approx(-.09)
        assert miss["entry_date"] == "2025-01-02" and miss["exit_date"] == "2025-01-03"
        rows = client.get("/api/predictions?country=US").json()
        legacy = next(row for row in rows if row["symbol"] == "LEGACY")
        assert legacy["outcome"] == "legacy_unverified" and legacy["hit"] is None
        assert [r["symbol"] for r in client.get("/api/predictions?status=pending&symbol=MISSING").json()] == ["MISSING"]
    engine.dispose()


def test_briefing_keeps_saved_date_when_research_date_is_missing(monkeypatch):
    engine = create_engine("sqlite://", poolclass=StaticPool,
                           connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    sessions = sessionmaker(bind=engine, expire_on_commit=False)
    monkeypatch.setattr(main, "SessionLocal", sessions)
    with sessions.begin() as s:
        s.add(RecommendationSnapshot(
            as_of_date=date(2025, 1, 2), task="morning_briefing", market="IN", horizon="20d",
            payload={"briefing": {"as_of": None, "verdict": "NO_RECOMMENDATION"}},
        ))
    with TestClient(main.app) as client:
        result = client.get("/api/briefing?market=IN").json()
        assert result["as_of"] is None
        assert result["snapshot_date"] == "2025-01-02"
        assert result["verdict"] == "NO_RECOMMENDATION"
    engine.dispose()


def test_direction_accuracy_excludes_neutral_and_calibrates_to_excess():
    result = decisions._eval_metrics([
        {"direction": "UP", "realized_return": .03, "excess_return": -.07, "p_outperform": .8},
        {"direction": "NEUTRAL", "realized_return": -.02, "excess_return": .03, "p_outperform": .5},
        {"direction": "ABSTAIN", "realized_return": .04, "excess_return": .02},
    ])
    assert result["n_decided"] == result["n_neutral"] == result["n_abstain"] == 1
    assert result["directional_accuracy"] == 1
    assert result["calibration"]["realized_outperformance_rate"] == .5
