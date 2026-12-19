from datetime import date, datetime, timedelta, timezone

import pandas as pd
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from apex.ai import ollama
from apex.api import main, operations
from apex.ml import meta, quantile, tasks
from apex.models import Base, DirectionPrediction, OpportunityState, Security, Signal, SignalScore


def test_unknown_benchmark_outcomes_are_excluded():
    dates = pd.bdate_range("2025-01-01", periods=4)
    prices = pd.DataFrame({"A": [100, 104, 108, 110], "B": [100, 98, None, 120]}, index=dates)
    benchmark = pd.Series([100, 101, 102, 103], index=dates)
    result = tasks.task_c_outperform(prices, benchmark, "1d")
    assert result.loc[(dates[0], "A")] == 1
    assert result.loc[(dates[0], "B")] == 0
    assert (dates[1], "B") not in result.index
    assert dates[-1] not in result.index.get_level_values("date")


def test_models_score_the_latest_unlabelled_features_by_symbol(monkeypatch):
    dates = pd.bdate_range("2025-01-01", periods=61)
    x = pd.DataFrame([(d, symbol, value) for d in dates[:-1] for symbol, value in
                      [("Z", .7), ("A", .1), ("B", .6), ("C", .4)]],
                     columns=["date", "symbol", "factor"]).sample(frac=1, random_state=2)
    latest = pd.DataFrame({"date": [dates[-1], dates[-1]], "symbol": ["Z", "A"], "factor": [.25, .75]})
    dataset = {"X": x, "y": x[["date", "symbol"]].assign(y=1), "X_latest": latest}
    fit_shapes = []

    class Model:
        def fit(self, features, labels):
            fit_shapes.append(len(features))

        def predict(self, features):
            return features[:, 0]

    monkeypatch.setattr(quantile, "_hgb_quantile_factory", lambda q: Model)
    monkeypatch.setattr(meta.zoo, "get_model", lambda name: {"factory": Model})
    monkeypatch.setattr(meta, "_member_proba", lambda model, features: model.predict(features))
    out = quantile.predict_bands(dataset, quantiles=(.5,))
    assert out["latest_date"] == dates[-1].date().isoformat()
    assert {r["symbol"]: r["median"] for r in out["bands"]} == {"Z": .25, "A": .75}
    out = meta.member_latest_scores(dataset, ["dummy"])
    assert out["as_of"] == dates[-1].date().isoformat()
    assert out["scores"] == {"Z": {"p_dummy": .25}, "A": {"p_dummy": .75}}
    assert fit_shapes[-1] == len(x)


def test_market_scoped_overview_and_ollama_fallback(monkeypatch):
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    sessions = sessionmaker(bind=engine, expire_on_commit=False)
    monkeypatch.setattr(main, "SessionLocal", sessions)
    monkeypatch.setattr(operations, "SessionLocal", sessions)
    monkeypatch.setattr(main, "health_report", lambda: {"ok": True})
    monkeypatch.setattr(ollama.CLIENT, "available", lambda: False)
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    with sessions.begin() as s:
        for market, symbol in [("US", "USX"), ("IN", "INX")]:
            s.add(Security(security_id=symbol, country=market, exchange=market, symbol=symbol, name=symbol))
            s.add_all(Signal(security_id=symbol, signal_type="test", available_at=now)
                      for _ in range(205))
            s.add(Signal(security_id=symbol, signal_type="test", available_at=now-timedelta(days=3)))
            s.add_all([
                DirectionPrediction(market=market, symbol=symbol, as_of_date=date(2025, 1, 2),
                                    horizon="20d", direction="NEUTRAL"),
                DirectionPrediction(market=market, symbol=symbol, as_of_date=date(2025, 1, 1),
                                    horizon="20d", direction="UP"),
                SignalScore(security_id=symbol, as_of=date(2025, 1, 2), opportunity_score=60,
                            state=OpportunityState.SETUP_FORMING),
            ])
    with TestClient(main.app) as client:
        assert client.get("/api/overview?country=US").json()["counts"]["signals_24h"] == 205
        assert client.get("/api/overview").json()["counts"]["signals_24h"] == 410
        result = client.get("/api/recommendations?latest_only=true&country=US&horizon=20d").json()
        assert [(x["symbol"], x["direction"]) for x in result["decisions"]] == [("USX", "NEUTRAL")]
        assert [x["symbol"] for x in result["setups"]] == ["USX"]
        ai = client.get("/api/ai/status").json()
        assert not ai["reachable"] and ai["news_processing"] == "rule_based"
        assert ai["models"]["news_and_explanations"]["installed"] is None
    engine.dispose()
