"""Tests for autonomous engine fixes: scheduler, feeds, NSE announcements,
Ollama model checks, entity resolution, batch price updates, and API engine endpoints."""
from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

_TMP = Path(os.environ.get("APEX_TEST_TMP", "/tmp/apex_test"))
os.environ.setdefault("APEX_DATABASE_URL", f"sqlite:///{_TMP}/test.db")
os.environ.setdefault("APEX_DATA_DIR", str(_TMP / "data"))

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from apex.db import SessionLocal, init_db
from apex.models import (
    AssetType,
    ListingStatus,
    Security,
    Segment,
    WorkerHeartbeat,
    WorkerStatus,
)


@pytest.fixture(autouse=True)
def _db():
    init_db()
    with SessionLocal() as s:
        s.query(WorkerHeartbeat).delete()
        s.commit()
    yield


def test_parse_feed_strips_utf8_bom():
    from apex.workers.news import parse_feed

    xml = "\ufeff<?xml version='1.0' encoding='utf-8'?><rss version='2.0'><channel><item><title>Fed Statement</title><link>https://example.com/1</link><description>Rate unchanged</description></item></channel></rss>"
    items = parse_feed(xml)
    assert len(items) == 1
    assert items[0]["title"] == "Fed Statement"


def test_normalize_nse_announcements_handles_bad_payloads():
    from apex.connectors.india import _normalize_nse_announcements

    assert _normalize_nse_announcements("not-a-list") == []
    assert _normalize_nse_announcements({"msg": "error"}) == []
    rows = _normalize_nse_announcements([
        "bad-row",
        {
            "symbol": "reliance",
            "sm_name": "Reliance Industries",
            "desc": "Board meeting",
            "an_dt": "05-Dec-2026 19:00:00",
            "attchmntFile": "https://nsearchives.nseindia.in/corporate/x.pdf",
        },
    ])
    assert len(rows) == 1
    assert rows[0]["symbol"] == "RELIANCE"
    assert rows[0]["attachment"].startswith("https://")


def test_ollama_has_model_prevents_404_storm():
    from apex.ai.ollama import OllamaClient

    client = OllamaClient("http://localhost:11434")
    with patch.object(client, "available", return_value=True), patch.object(
        client, "models", return_value=["qwen2.5vl:latest"]
    ), patch("apex.ai.ollama.requests.post") as mock_post:
        assert client.has_model("qwen2.5vl:latest") is True
        assert client.has_model("qwen2.5:3b-instruct") is False
        out, meta = client.generate("qwen2.5:3b-instruct", "hello")
        assert out is None
        assert "not installed" in meta["error"]
        mock_post.assert_not_called()


def test_scheduler_error_retries_fast_and_lock_works():
    from apex.scheduler import (
        Scheduler,
        acquire_scheduler_lock,
        release_scheduler_lock,
    )
    from apex.workers.base import Schedule, Worker

    class DummyWorker(Worker):
        name = "dummy_fast_retry"
        schedule = Schedule(kind="interval", seconds=21600)

        def run(self) -> None:
            pass

    now = datetime.now(timezone.utc).replace(tzinfo=None)
    with SessionLocal() as s:
        s.add(
            WorkerHeartbeat(
                worker="dummy_fast_retry",
                status=WorkerStatus.ERROR,
                last_run_at=now - timedelta(seconds=310),
                last_success_at=None,
                run_count=0,
            )
        )
        s.commit()

    sched = Scheduler([DummyWorker()], tick_seconds=60)
    assert sched._interval_due(sched.workers["dummy_fast_retry"], now) is True

    release_scheduler_lock()
    assert acquire_scheduler_lock() is True
    assert acquire_scheduler_lock() is True  # re-entrant in same process
    release_scheduler_lock()


def test_resolve_name_country_and_symbol_prefix():
    from apex.intelligence.entities import resolve_name

    with SessionLocal() as s:
        s.query(Security).filter(Security.symbol == "JIOFIN_TST").delete()
        s.add(
            Security(
                security_id="sec-jio-tst",
                symbol="JIOFIN_TST",
                name="JIOFIN_TST",
                country="IN",
                exchange="NSE",
                asset_type=AssetType.EQUITY,
                segment=Segment.MAINBOARD,
                currency="INR",
                status=ListingStatus.ACTIVE,
            )
        )
        s.commit()

    m = resolve_name("jiofin_t", country="IN")
    assert m is not None
    assert m.symbol == "JIOFIN_TST"
    assert resolve_name("jiofin_t", country="US") is None


def test_extract_batch_frame_normalizes_multiindex():
    from apex.analysis.prices import _extract_batch_frame

    idx = pd.to_datetime(["2026-12-01", "2026-12-02"])
    cols = pd.MultiIndex.from_tuples(
        [("AAPL", "Open"), ("AAPL", "High"), ("AAPL", "Low"), ("AAPL", "Close"), ("AAPL", "Volume")]
    )
    raw = pd.DataFrame(
        [[100.0, 102.0, 99.0, 101.0, 1000], [101.0, 103.0, 100.0, 102.5, 1200]],
        index=idx,
        columns=cols,
    )
    raw.index.name = "Date"
    out = _extract_batch_frame(raw, "AAPL")
    assert out is not None
    assert len(out) == 2
    assert list(out.columns) == ["date", "open", "high", "low", "close", "volume"]


def test_api_engine_and_worker_endpoints():
    from apex.api.main import app

    client = TestClient(app)
    r = client.get("/health")
    assert r.status_code == 200
    assert "engine" in r.json()

    r2 = client.get("/api/engine")
    assert r2.status_code == 200
    assert "mode" in r2.json()

    r3 = client.post("/api/workers/nonexistent_worker/run")
    assert r3.status_code == 404


def test_classifier_word_boundary_and_stop_acronyms():
    from apex.intelligence.classifier import classify
    from apex.intelligence.entities import resolve_mention, candidate_symbols_from_text

    cls = classify(
        "Crompton Greaves Consumer Electricals Limited: Awarding of order(s)/contract(s)",
        "Company received letter of award for solar pumps.",
    )
    assert cls["event_type"] == "order_win"

    cls2 = classify(
        "RBI hikes repo rate by 50 bps; FPI flows steady",
        "Monetary policy committee MPC reviewed PSU bank liquidity.",
    )
    for bad in ("RBI", "MPC", "FPI", "PSU", "BPS"):
        assert bad not in cls2["companies_mentioned"]
        assert resolve_mention(bad, "IN") is None
        assert bad not in candidate_symbols_from_text("RBI MPC PSU FPI SEBI")


def test_short_query_never_substring_matches_company_name():
    from apex.intelligence.entities import resolve_name

    with SessionLocal() as s:
        s.query(Security).filter(Security.symbol == "HESTERBIO").delete()
        s.add(
            Security(
                security_id="sec-hester-tst",
                symbol="HESTERBIO",
                name="Hester Biosciences Limited",
                country="IN",
                exchange="NSE",
                asset_type=AssetType.EQUITY,
                segment=Segment.MAINBOARD,
                currency="INR",
                status=ListingStatus.ACTIVE,
            )
        )
        s.commit()

    assert resolve_name("RBI", "IN") is None
    assert resolve_name("bio", "IN") is None


def test_api_stocks_recommendations_company_and_watchlist():
    from apex.api.main import app
    from apex.models import Watchlist, WatchlistItem

    with SessionLocal() as s:
        s.query(WatchlistItem).delete()
        s.query(Watchlist).delete()
        s.query(Security).filter(Security.symbol == "TCS_TST").delete()
        s.add(
            Security(
                security_id="sec-tcs-tst",
                symbol="TCS_TST",
                name="Tata Consultancy Test",
                country="IN",
                exchange="NSE",
                asset_type=AssetType.EQUITY,
                segment=Segment.MAINBOARD,
                currency="INR",
                status=ListingStatus.ACTIVE,
            )
        )
        s.commit()

    client = TestClient(app)
    r = client.post("/api/watchlists/default/toggle", json={"symbol": "TCS_TST", "country": "IN"})
    assert r.status_code == 200 and r.json()["watched"] is True

    r2 = client.get("/api/stocks?country=IN&q=TCS_TST")
    assert r2.status_code == 200
    assert any(row["symbol"] == "TCS_TST" and row["watched"] is True for row in r2.json())

    r3 = client.get("/api/recommendations")
    assert r3.status_code == 200
    assert set(r3.json().keys()) >= {"decisions", "verdicts", "setups"}

    r4 = client.get("/api/company/TCS_TST?market=IN&live=false")
    assert r4.status_code == 200
    assert r4.json()["security"]["symbol"] == "TCS_TST"


def test_screener_parse_top_ratios_and_us_ownership():
    from apex.connectors.shareholding_detail import parse_top_ratios
    from apex.intelligence.ownership import latest_ownership, record_us_ownership

    html = """
    <a href="/market/IN02/IN0201/">Petroleum Products</a>
    <a href="/market/IN02/IN0201/IN020101/">Refineries &amp; Marketing</a>
    <ul id="top-ratios">
      <li><span class="name">Market Cap</span><span>₹ 18,15,525 Cr.</span></li>
      <li><span class="name">Stock P/E</span><span>22.1</span></li>
      <li><span class="name">Book Value</span><span>₹ 698</span></li>
      <li><span class="name">Dividend Yield</span><span>0.45 %</span></li>
      <li><span class="name">ROCE</span><span>10.3 %</span></li>
      <li><span class="name">ROE</span><span>8.91 %</span></li>
    </ul>
    """
    parsed = parse_top_ratios(html)
    assert parsed["market_cap"] == 1815525 * 1e7
    assert parsed["pe_ratio"] == 22.1
    assert parsed["roce"] == pytest.approx(0.103)
    assert parsed["roe"] == pytest.approx(0.0891)
    assert parsed["sector"] == "Petroleum Products"
    assert parsed["industry"] == "Refineries & Marketing"

    res = record_us_ownership(
        "AAPL_TST",
        {"heldPercentInsiders": 0.02, "heldPercentInstitutions": 0.625},
        market="US",
    )
    assert res["snapshots"] == 1
    own = latest_ownership("AAPL_TST", market="US")
    assert own["promoter_pct"] == 2.0
    assert own["fii_pct"] == 62.5


def test_shp_xbrl_pledge_extraction(monkeypatch):
    from apex.connectors import india_filings as conn
    from apex.intelligence import insider as ins

    xml = b"""<?xml version="1.0"?>
    <xbrli:xbrl xmlns:xbrli="http://www.xbrl.org/2003/instance"
      xmlns:in-bse-shp="http://www.bseindia.com/xbrl/shp/2017">
      <in-bse-shp:DateOfReport contextRef="MainI">2026-09-30</in-bse-shp:DateOfReport>
      <in-bse-shp:NumberOfShares contextRef="ShareholdingOfPromoterAndPromoterGroup_ContextI">2000</in-bse-shp:NumberOfShares>
      <in-bse-shp:ShareholdingAsAPercentageOfTotalNumberOfShares contextRef="ShareholdingOfPromoterAndPromoterGroup_ContextI">0.50</in-bse-shp:ShareholdingAsAPercentageOfTotalNumberOfShares>
      <in-bse-shp:NumberOfSharesEncumbered contextRef="ShareholdingOfPromoterAndPromoterGroup_ContextI">500</in-bse-shp:NumberOfSharesEncumbered>
      <in-bse-shp:EncumberedSharesHeldAsPercentageOfTotalNumberOfShares contextRef="ShareholdingOfPromoterAndPromoterGroup_ContextI">0.25</in-bse-shp:EncumberedSharesHeldAsPercentageOfTotalNumberOfShares>
    </xbrli:xbrl>"""

    class _FakeNS:
        @staticmethod
        def nsefetch(url):
            return [{"date": "30-SEP-2026", "broadcastDate": "20-OCT-2026 10:00:00", "xbrl": "https://x/SHP.xml"}]

    class _Resp:
        content = xml
        def raise_for_status(self):
            return None

    class _Sess:
        def get(self, *a, **k):
            return _Resp()

    monkeypatch.setattr(conn, "_ns", lambda: _FakeNS())
    monkeypatch.setattr(conn, "_archive_session", lambda: _Sess())
    monkeypatch.setattr(conn, "pledge_data", lambda: conn.ProviderResult(ok=True, source="nse", data=[]))
    res = ins.ingest_pledge_data(market="IN", symbols=["PLDGX"])
    assert res["snapshots"] == 1
    hist = ins.pledge_history("PLDGX", market="IN")
    assert len(hist) == 1
    assert hist[0]["pct_of_promoter"] == 25.0
    assert hist[0]["pct_of_total"] == 12.5


def test_ingest_sast_filings(monkeypatch):
    from apex.connectors import india_filings as conn
    from apex.intelligence import insider as ins

    rows = [
        {
            "symbol": "ORIENTBELL",
            "acqSaleType": "Acquisition",
            "acquirerName": "Promoter A",
            "noOfShareAcq": "1000",
            "totAftShare": "12.5",
            "promoterType": "Y",
            "regType": "Reg29(2)",
            "sysTime": "03-Dec-2026 17:37",
        }
    ]
    monkeypatch.setattr(conn, "sast_reg29", lambda: conn.ProviderResult(ok=True, source="nse.sast-reg29", data=rows))
    r1 = ins.ingest_sast_filings(market="IN")
    r2 = ins.ingest_sast_filings(market="IN")
    assert r1["events"] == 1
    assert r2["events"] == 0 and r2["skipped"] == 1


def test_seed_default_ir_sources_and_feeds():
    from apex.intelligence.ir import DEFAULT_IR_SOURCES, list_sources, seed_default_ir_sources
    from apex.models import IrSource
    from apex.workers.news import FEEDS

    with SessionLocal() as s:
        s.query(IrSource).delete()
        s.commit()

    n = seed_default_ir_sources()
    assert n == len(DEFAULT_IR_SOURCES)
    assert seed_default_ir_sources() == 0
    assert len(list_sources(enabled_only=True)) == len(DEFAULT_IR_SOURCES)

    names = {f["name"] for f in FEEDS}
    assert "yahoo-markets" not in names
    assert {"rbi-press", "cnbc-investing", "google-us-mkts"} <= names


def test_install_user_service_has_linger_and_host():
    txt = open("apex/deploy/install_user_service.sh", encoding="utf-8").read()
    assert "loginctl enable-linger" in txt
    assert "APEX_API_HOST" in txt


def test_pit_store_rankings_and_api_endpoints(tmp_path, monkeypatch):
    import numpy as np
    from types import SimpleNamespace
    from apex.analysis import prices as price_store
    from apex.api.main import app
    from apex.ml import pit_store
    from apex.research import rankings

    pdir = tmp_path / "prices"
    (pdir / "IN").mkdir(parents=True)
    fake_settings = SimpleNamespace(price_dir=pdir, data_dir=tmp_path)
    monkeypatch.setattr(pit_store, "SETTINGS", fake_settings)
    monkeypatch.setattr(price_store, "SETTINGS", fake_settings)

    dates = pd.bdate_range("2025-01-01", periods=280)
    rng = np.random.default_rng(7)
    with SessionLocal() as s:
        for i, sym in enumerate(("ALPHA", "BETA", "GAMMA", "DELTA", "EPSILON")):
            s.merge(
                Security(
                    security_id=f"sec-rk-{sym}",
                    symbol=sym,
                    name=f"{sym} Ltd",
                    country="IN",
                    exchange="NSE",
                    asset_type=AssetType.EQUITY,
                    segment=Segment.MAINBOARD,
                    currency="INR",
                    status=ListingStatus.ACTIVE,
                )
            )
            rets = rng.normal(0.0005 * (i + 1), 0.015, size=len(dates))
            close = 100.0 * np.cumprod(1.0 + rets)
            df = pd.DataFrame({
                "date": dates,
                "open": close * 0.995,
                "high": close * 1.01,
                "low": close * 0.99,
                "close": close,
                "volume": np.full(len(dates), 500_000.0 * (i + 1)),
            })
            df.to_parquet(pdir / "IN" / f"{sym}.parquet", index=False)
        s.commit()

    mat = pit_store.materialize_price_features("IN")
    assert mat["n_symbols"] == 5 and mat["n_rows"] == 5 * len(dates)

    rk = rankings.rank_market("IN", persist=True, top_n=5, refresh_panel=False)
    assert rk["n_universe"] == 5
    assert rk["persisted_rows"] == 5 * 12  # 4 horizons + 8 categories

    bm = rankings.benchmark_rankers(
        "IN", horizon="20d", max_symbols=5, n_splits=2,
        model_names=["ridge_reg", "lgbm_reg", "lgbm_rank"], persist_runs=True,
    )
    assert len(bm["leaderboard"]) == 3

    client = TestClient(app)
    r_rk = client.get("/api/rankings?market=IN&category=horizon:20d&limit=5")
    assert r_rk.status_code == 200 and len(r_rk.json()["items"]) == 5

    r_lb = client.get("/api/ml/leaderboard?market=IN")
    assert r_lb.status_code == 200 and len(r_lb.json()["runs"]) >= 3

    r_cov = client.get("/api/pit/coverage")
    assert r_cov.status_code == 200 and r_cov.json()["markets"]["IN"]["price_parquets"] == 5

    # Knowledge graph, Champion-Challenger, Portfolio simulation & Alpha Lab APIs
    with SessionLocal() as s:
        for sym in ("ALPHA", "BETA"):
            row = s.get(Security, f"sec-rk-{sym}")
            if row is not None:
                row.sector = "Technology"
                row.industry = "Software"
        s.commit()

    r_gr = client.get("/api/graph/company/ALPHA?market=IN")
    assert r_gr.status_code == 200 and "BETA" in r_gr.json()["sector_peers"]

    r_pf = client.get("/api/portfolio/simulate?market=IN&category=horizon:20d&top_k=5")
    assert r_pf.status_code == 200 and r_pf.json()["n_holdings"] == 5

    r_ch = client.get("/api/champion?market=IN")
    assert r_ch.status_code == 200 and "governance" in r_ch.json() and "weights" in r_ch.json()

    r_al = client.get("/api/alpha-lab?market=IN")
    assert r_al.status_code == 200 and set(r_al.json().keys()) >= {"candidates", "experiments", "health"}

    r_surv = client.get("/api/surveillance?market=IN&days=14")
    assert r_surv.status_code == 200 and set(r_surv.json().keys()) >= {"insider_clusters", "volume_key_moments"}
