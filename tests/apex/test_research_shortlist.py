from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from apex.api import main
from apex.models import (
    Base, Event, EventSecurity, EventType, FundamentalSnapshot, GovernmentContract, NewsItem,
    OpportunityState, OwnershipSnapshot, PolicyExposure, RecommendationSnapshot, Security, SignalScore,
    SourceTier,
)
from apex.research import shortlist


def test_shortlist_requires_current_evidence_and_links_only_matching_sources(monkeypatch):
    engine = create_engine("sqlite://", poolclass=StaticPool,
                           connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    sessions = sessionmaker(bind=engine, expire_on_commit=False)
    monkeypatch.setattr(main, "SessionLocal", sessions)
    monkeypatch.setattr(shortlist, "SessionLocal", sessions)
    now = datetime.now(timezone.utc)
    recently = now.replace(tzinfo=None) - timedelta(hours=1)
    session = now.astimezone(ZoneInfo("Asia/Kolkata")).date() - timedelta(days=2)
    monkeypatch.setattr(shortlist.prices, "load",
                        lambda *args: pd.DataFrame({"date": [pd.Timestamp(session)]}))

    with sessions.begin() as s:
        for symbol in ("ACME", "STALE", "NOFUND"):
            s.add(Security(security_id=symbol, symbol=symbol, name=f"{symbol} Engines Ltd",
                           country="IN", exchange="NSE", provider_refs={"yfinance": symbol + ".NS"}))
            price = session - timedelta(days=1) if symbol == "STALE" else session
            s.add(SignalScore(security_id=symbol, as_of=session, opportunity_score=80,
                              state=OpportunityState.SETUP_FORMING, evidence={"signal": {"date": str(price)}}))
            if symbol != "NOFUND":
                s.add(FundamentalSnapshot(security_id=symbol, period_end=session,
                                          metrics={"roe": .1, "profit_margin": .12, "revenue_growth": .18},
                                          source="yfinance.info", retrieved_at=recently))
        for n, title in enumerate(("Acme Engines announces a new supply order", "Other issuer files in BSE")):
            key = f"source{n}"
            s.add(NewsItem(item_id=key, url=f"https://www.nseindia.com/{key}", publisher="NSE",
                           title=title, content_hash=key, published_at=recently))
            s.add(Event(event_id=key, item_id=key, country="IN", event_type=EventType.ORDER_WIN,
                        headline="Generated headline", source_tier=SourceTier.OFFICIAL_DISCLOSURE,
                        published_at=recently, created_at=recently))
            s.add(EventSecurity(event_id=key, security_id="ACME"))
        for old, value in [(False, 45.2), (True, 44.8)]:
            s.add(OwnershipSnapshot(market="IN", symbol="ACME",
                                    pattern_date=session - timedelta(days=90 if old else 0),
                                    promoter_pct=value, retrieved_at=recently))
        s.add(GovernmentContract(security_id="ACME", title="Equipment notice — awarded to a bidder",
                                 source_url="https://www.worldbank.org/notice",
                                 awarded_on=session, created_at=recently))
        s.add(PolicyExposure(security_id="ACME", policy="Uncorroborated claim",
                             source="https://rumour.example/post", created_at=recently))
        s.add(RecommendationSnapshot(market="IN", task="morning_briefing", horizon="20d",
                                     as_of_date=session, created_at=recently, payload={"briefing": {
                                         "recommendation": {"symbol": "ACME.NS", "p_outperform": .7,
                                                            "evidence": {"forecast_inputs": {
                                                                "return_distribution_date": str(session)}}}}}))

    with TestClient(main.app) as client:
        response = client.get("/api/research/shortlist?country=IN&limit=12")
        assert response.status_code == 200, response.text
        candidate, = response.json()["markets"][0]["candidates"]
        assert candidate["symbol"] == "ACME"
        assert candidate["price_date"] == str(session)
        assert candidate["fundamentals"]["period_end"] is None
        assert candidate["briefing"]["p_outperform"] == .7
        assert candidate["news"][0]["title"] == "Acme Engines announces a new supply order"
        assert len(candidate["news"]) == 1
        assert "cash collection" in candidate["outlook"]
        assert candidate["ownership"]["change_pp"]["promoter_pct"] == .4
        assert [item["title"] for item in candidate["public_exposure"]] == ["Equipment notice"]
        assert client.get("/api/research/shortlist?country=IN&limit=16").status_code == 422
    engine.dispose()
