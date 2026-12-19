from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from threading import Barrier, Event

import pandas as pd
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from apex.analysis import market_monitor
from apex.api import main
from apex.models import Base, ListingStatus, OpportunityState, Security, SignalScore


def test_market_monitor_reports_session_comparison_and_fallbacks(monkeypatch):
    class FrozenDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            checked = datetime(2026, 7, 3, 21, tzinfo=timezone.utc)
            return checked.astimezone(tz) if tz else checked.replace(tzinfo=None)

    monkeypatch.setattr(market_monitor, "datetime", FrozenDatetime)
    code = "US"
    benchmark, second, other = market_monitor.BASKETS[code][:3]
    monkeypatch.setattr(market_monitor, "BASKETS", {code: (benchmark, second, other)})
    monkeypatch.setattr(market_monitor, "_intraday", {code: {}})
    monkeypatch.setattr(market_monitor, "_last_received", {code: set()})
    monotonic = [1]
    monkeypatch.setattr(market_monitor, "monotonic", lambda: monotonic[0])
    monkeypatch.setattr(market_monitor, "_next_fetch", {})
    index = pd.DatetimeIndex(
        ["2026-07-01 19:55", "2026-07-02 13:30", "2026-07-02 13:35", "2026-07-02 20:00"],
        tz="UTC", name="Datetime",
    )
    df = pd.DataFrame({
        (benchmark[0], "Close"): [100, 101, 105, 200],
        (benchmark[0], "High"): [101, 102, 106, 201],
        (benchmark[0], "Low"): [99, 100, 104, 199],
        (second[0], "Close"): [50, None, None, None],
    }, index=index)
    daily = pd.DataFrame({"date": pd.to_datetime(["2026-07-01", "2026-07-02"]),
                          "close": [10.0, 12.0]})
    monkeypatch.setattr(market_monitor.prices, "load", lambda *args: daily)
    downloads = []

    def download(symbols):
        downloads.append(symbols)
        return df if len(downloads) == 1 else pd.DataFrame()

    monkeypatch.setattr(market_monitor, "_download", download)
    client = TestClient(main.app)
    response = client.get("/api/market-monitor?market=US")
    assert response.status_code == 200
    snapshot = response.json()
    assert snapshot["session_date"] == "2026-07-02"
    assert snapshot["breadth"] == {"up": 1, "down": 0, "flat": 0,
                                   "sample_size": 1, "basket_size": 3}
    current, older, fallback = snapshot["instruments"]
    assert current["change_pct"] == 5.0
    assert current["bar_start"] == "2026-07-02T09:35:00-04:00"
    assert current["session_low"] == 100 and current["session_high"] == 106
    assert len(current["series"]) == 2
    assert older["session_date"] == "2026-07-01"
    assert fallback["status"] == "daily_fallback"
    assert "bar_start" not in fallback

    assert client.get("/api/market-monitor?market=US").status_code == 200
    assert len(downloads) == 1
    monotonic[0] += market_monitor.REFRESH_SECONDS
    snapshot = client.get("/api/market-monitor?market=US").json()
    assert snapshot["instruments"][0]["status"] == "cached_intraday"
    assert snapshot["instruments"][1]["status"] == "daily_fallback"
    assert len(downloads) == 2
    assert client.get("/api/market-monitor?market=XX").status_code == 422


def test_latest_opportunity_state_filters_after_selecting_latest_row(monkeypatch):
    engine = create_engine("sqlite://", poolclass=StaticPool,
                           connect_args={"check_same_thread": False})
    try:
        Base.metadata.create_all(engine)
        sessions = sessionmaker(bind=engine)
        monkeypatch.setattr(main, "SessionLocal", sessions)
        now = datetime(2026, 7, 2, tzinfo=timezone.utc)
        with sessions() as s:
            s.add_all([
                Security(security_id="aa", symbol="AAA", name="A", country="US", exchange="NYSE"),
                Security(security_id="bb", symbol="BBB", name="B", country="IN", exchange="NSE"),
                Security(security_id="dd", symbol="DDD", name="D", country="US", exchange="NYSE",
                         status=ListingStatus.DELISTED),
            ])
            s.flush()
            s.add_all([
                SignalScore(security_id=key, state=state, opportunity_score=value,
                            as_of=now.date(), created_at=now.replace(hour=hour),
                            evidence={"signal": {"date": "2026-07-01"}})
                for key, state, value, hour in [
                    ("aa", OpportunityState.CONFIRMED_SETUP, 99, 0),
                    ("aa", OpportunityState.WATCH, 20, 1),
                    ("bb", OpportunityState.WATCH, 90, 1),
                    ("dd", OpportunityState.CONFIRMED_SETUP, 100, 1),
                ]
            ])
            s.commit()
        client = TestClient(main.app)
        rows = client.get("/api/scores?country=US&latest_only=true").json()
        assert [(row["symbol"], row["score"], row["price_as_of"]) for row in rows] == [
            ("AAA", 20, "2026-07-01")
        ]
        assert client.get("/api/scores?country=US&latest_only=true&state=CONFIRMED_SETUP").json() == []
    finally:
        engine.dispose()


def test_yahoo_batch_calls_do_not_share_inflight_state(monkeypatch):
    import yfinance as yf

    ready = Barrier(2)
    in_provider = Event()
    overlaps = []

    def provider(symbols, **kwargs):
        if in_provider.is_set():
            overlaps.append(symbols)
        in_provider.set()
        try:
            # The other caller reaches the shared wrapper while this call waits.
            Event().wait(0.05)
        finally:
            in_provider.clear()
        return pd.DataFrame({"symbol": symbols})

    def call(symbol):
        ready.wait(timeout=2)
        return market_monitor.prices.download_yf([symbol]).iloc[0]["symbol"]

    monkeypatch.setattr(yf, "download", provider)
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(call, ("SPY", "^NSEI"))) == ["SPY", "^NSEI"]
    assert not overlaps
