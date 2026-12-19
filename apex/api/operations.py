"""Market monitor and operational endpoints used by the local dashboard."""

from __future__ import annotations

from itertools import islice
from threading import Lock
from datetime import datetime, timezone

from fastapi import APIRouter, BackgroundTasks, HTTPException, Query
from pydantic import BaseModel
from sqlalchemy import case, func, select
from sqlalchemy.exc import IntegrityError

from apex.analysis import market_monitor, prices
from apex.core.markets import MARKETS
from apex.db import SessionLocal
from apex.logging import get_logger
from apex.models import (
    DirectionPrediction, InvestmentVerdict, JobCheckpoint, ListingStatus, OpportunityState, Security,
    Signal, SignalScore, Watchlist, WatchlistItem, WorkerHeartbeat, WorkerStatus,
)

router = APIRouter()
log = get_logger("apex.api.operations")
_pending: set[str] = set()
_pending_lock = Lock()


def market_code(value: str) -> str:
    aliases = {"INDIA": "IN", "USA": "US"}
    code = value.strip().upper()
    code = aliases.get(code, code)
    if code not in MARKETS:
        raise HTTPException(422, "market must be IN or US")
    return code


@router.get("/api/market-monitor")
def market_snapshot(market: str) -> dict:
    return market_monitor.snapshot(market_code(market))


@router.get("/api/engine")
def engine() -> dict:
    from apex.scheduler import scheduler_lock_pid

    pid = scheduler_lock_pid()
    return {"mode": "external" if pid else "stopped", "running": pid is not None,
            "external_pid": pid}


@router.post("/api/workers/{name}/run", status_code=202)
def run_worker(name: str, background: BackgroundTasks) -> dict:
    from apex.workers.registry import WORKERS

    cls = WORKERS.get(name)
    if cls is None:
        raise HTTPException(404, "unknown worker")
    with _pending_lock, SessionLocal() as s:
        beat = s.get(WorkerHeartbeat, name)
        if name in _pending or (beat and beat.status == WorkerStatus.RUNNING):
            raise HTTPException(409, "worker is already running")
        if len(_pending) >= 2:
            raise HTTPException(429, "two manual worker runs are already queued")
        _pending.add(name)

    def run() -> None:
        try:
            cls().run_once()
        except Exception as exc:
            log.warning("manual_worker_run_failed", worker=name, error=str(exc))
        finally:
            with _pending_lock:
                _pending.discard(name)

    background.add_task(run)
    return {"worker": name, "status": "queued"}


class BriefingRequest(BaseModel):
    market: str = "IN"


@router.post("/api/briefing/run", status_code=202)
def run_briefing(payload: BriefingRequest, background: BackgroundTasks) -> dict:
    return run_worker(f"morning_briefing_{market_code(payload.market).lower()}", background)


def _find_security(s, symbol: str, country: str) -> Security:
    symbol = symbol.strip().upper()
    exchange = {".NS": "NSE", ".BO": "BSE"}.get(symbol[-3:]) if country == "IN" else None
    query = select(Security).where(
        Security.country == country, Security.status == ListingStatus.ACTIVE,
        Security.symbol == (symbol[:-3] if exchange else symbol),
    )
    if exchange:
        query = query.where(Security.exchange.startswith(exchange))
    sec = s.scalars(query.order_by((Security.exchange == "NSE").desc(),
                                   Security.exchange, Security.security_id)).first()
    if sec is None:
        raise HTTPException(404, f"security not found: {symbol} ({country})")
    return sec


def _default_watchlist(s) -> Watchlist | None:
    canonical = s.get(Watchlist, "default")
    if canonical:
        return canonical
    # Existing APEX dashboards used the oldest manual list as the default.
    return s.scalars(select(Watchlist).where(Watchlist.kind == "manual")
                     .order_by(Watchlist.created_at, Watchlist.watchlist_id)).first()


class WatchRequest(BaseModel):
    symbol: str
    country: str = "IN"
    watched: bool | None = None


@router.post("/api/watchlists/default/toggle")
def toggle_watch(payload: WatchRequest) -> dict:
    country = market_code(payload.country)
    with _pending_lock, SessionLocal() as s:
        sec = _find_security(s, payload.symbol, country)
        watchlist = _default_watchlist(s)
        if watchlist is None:
            watchlist = Watchlist(watchlist_id="default", name="Core Watchlist", kind="manual")
            s.add(watchlist)
            s.flush()
        item = s.scalars(select(WatchlistItem).filter_by(
            watchlist_id=watchlist.watchlist_id, security_id=sec.security_id
        )).one_or_none()
        watched = payload.watched if payload.watched is not None else item is None
        if watched and item is None:
            s.add(WatchlistItem(watchlist_id=watchlist.watchlist_id, security_id=sec.security_id))
        elif not watched and item is not None:
            s.delete(item)
        try:
            s.commit()
        except IntegrityError as exc:
            raise HTTPException(409, "watchlist changed concurrently") from exc
        return {"symbol": sec.symbol, "country": country, "watched": watched}


def _stored_price(sec: Security) -> dict:
    try:
        df = prices.load(sec.country, sec.yf_symbol)
    except (OSError, ValueError, KeyError):
        return {"bars": 0}
    if df.empty:
        return {"bars": 0}
    close = df["close"].to_numpy(dtype=float)

    def change(days: int) -> float | None:
        if len(close) <= days or not close[-days - 1] > 0:
            return None
        return round(float((close[-1] / close[-days - 1] - 1) * 100), 2)

    return {
        "bars": len(df), "last_date": df["date"].iloc[-1].date().isoformat(),
        "last_close": round(float(close[-1]), 4),
        "change_1d_pct": change(1), "ret_20d_pct": change(20), "ret_60d_pct": change(60),
    }


@router.get("/api/stocks")
def stocks(
    country: str | None = None, q: str = "", priced_only: bool = False,
    watched_only: bool = False, limit: int = Query(80, ge=1, le=200),
) -> list[dict]:
    from apex.api.main import _score_payload, _ser

    with SessionLocal() as s:
        watchlist = _default_watchlist(s)
        watched = {item.security_id for item in watchlist.items} if watchlist else set()
        query = select(Security).where(Security.status == ListingStatus.ACTIVE)
        if country:
            query = query.where(Security.country == market_code(country))
        if watched_only:
            query = query.where(Security.security_id.in_(watched))
        if q.strip():
            term = q.strip()
            query = query.where(Security.symbol.icontains(term, autoescape=True)
                                | Security.name.icontains(term, autoescape=True))
            query = query.order_by((Security.symbol == term.upper()).desc())
        query = query.order_by(Security.symbol, Security.exchange, Security.security_id)
        if priced_only:
            markets = (market_code(country),) if country else MARKETS
            stored = {code: set(prices.stored_symbols(code)) for code in markets}
            candidates = [
                sec for sec in islice(
                    (row for row in s.scalars(query.where(Security.country.in_(markets)))
                     if prices.path_for(row.country, row.yf_symbol).stem in stored[row.country]),
                    limit,
                )
            ]
        else:
            candidates = s.scalars(query.limit(limit)).all()
        ids = [sec.security_id for sec in candidates]
        counts = dict(s.execute(select(Signal.security_id, func.count())
                      .where(Signal.security_id.in_(ids)).group_by(Signal.security_id)).all())
        rank = func.row_number().over(
            partition_by=SignalScore.security_id,
            order_by=(SignalScore.as_of.desc(), SignalScore.created_at.desc(),
                      SignalScore.score_id.desc()),
        ).label("recency")
        ranked = select(SignalScore.score_id, rank).where(
            SignalScore.security_id.in_(ids)
        ).subquery()
        latest = {
            score.security_id: _score_payload(score)
            for score in s.scalars(select(SignalScore).join(
                ranked, ranked.c.score_id == SignalScore.score_id
            ).where(ranked.c.recency == 1))
        }
    return [
        {**_ser(sec), **_stored_price(sec), **latest.get(sec.security_id, {}),
         "signal_count": counts.get(sec.security_id, 0), "watched": sec.security_id in watched}
        for sec in candidates
    ]


@router.get("/api/recommendations")
def recommendations(country: str | None = None, limit: int = Query(20, ge=1, le=100),
                    latest_only: bool = False, horizon: str | None = None) -> dict:
    from apex.api.main import _score_rows

    code = market_code(country) if country else None
    decisions = select(DirectionPrediction)
    verdicts = select(InvestmentVerdict)
    if code:
        decisions = decisions.where(DirectionPrediction.market == code)
        verdicts = verdicts.where(InvestmentVerdict.market == code)
    if horizon:
        decisions = decisions.where(DirectionPrediction.horizon == horizon)
    if latest_only:
        latest = select(
            DirectionPrediction.market, DirectionPrediction.horizon,
            func.max(DirectionPrediction.as_of_date).label("day"),
        ).group_by(DirectionPrediction.market, DirectionPrediction.horizon).subquery()
        decisions = decisions.join(latest, (latest.c.market == DirectionPrediction.market)
                                  & (latest.c.horizon == DirectionPrediction.horizon)
                                  & (latest.c.day == DirectionPrediction.as_of_date))
    direction_order = case({"UP": 0, "DOWN": 1, "NEUTRAL": 2, "ABSTAIN": 3},
                           value=DirectionPrediction.direction, else_=4)
    with SessionLocal() as s:
        forecast_rows = s.scalars(decisions.order_by(
            DirectionPrediction.as_of_date.desc(), direction_order, DirectionPrediction.symbol,
            DirectionPrediction.market, DirectionPrediction.horizon).limit(limit)).all()
        verdict_rows = s.scalars(verdicts.order_by(InvestmentVerdict.as_of_date.desc(),
                                                 InvestmentVerdict.symbol).limit(limit)).all()

    forecasts = []
    for d in forecast_rows:
        evidence = d.evidence or {}
        quantitative = evidence.get("quantitative")
        q = quantitative if isinstance(quantitative, dict) else {}
        forecasts.append({
            "symbol": d.symbol, "market": d.market, "horizon": d.horizon,
            "direction": d.direction, "p_up": d.p_up,
            "p_outperform": d.p_outperform if d.p_outperform is not None else d.p_up,
            "p_positive_return": q.get("p_positive_return"), "expected_return": d.expected_return,
            "return_q05": q.get("expected_shortfall_q05"), "confidence": q.get("confidence"),
            "uncertainty": d.uncertainty, "regime": d.regime, "reason": d.direction_reason,
            "as_of": d.as_of_date.isoformat(),
            "forecast_inputs": evidence.get("forecast_inputs") or {},
        })
    return {
        "decisions": forecasts,
        "verdicts": [
            {"symbol": v.symbol, "market": v.market, "horizon": v.horizon_label,
             "verdict": v.verdict, "confidence": v.confidence,
             "as_of": v.as_of_date.isoformat()} for v in verdict_rows
        ],
        "setups": _score_rows(code, limit, True, (
            OpportunityState.CONFIRMED_SETUP, OpportunityState.SETUP_FORMING)),
    }


@router.get("/api/ai/status")
def ai_status() -> dict:
    from apex.ai.ollama import CLIENT
    from apex.config import SETTINGS

    enabled = SETTINGS.ollama_enabled
    reachable = enabled and CLIENT.available()
    installed = CLIENT.models() if reachable else []
    configured = {"news_and_explanations": SETTINGS.ollama_model_small,
                  "deep_event_extraction": SETTINGS.ollama_model_large,
                  "embedding_configuration": SETTINGS.ollama_embed_model}
    models = {role: {"name": name, "installed": CLIENT.has_model(name) if reachable else None}
              for role, name in configured.items()}
    news_ready = bool(reachable and models["news_and_explanations"]["installed"])
    with SessionLocal() as s:
        checkpoint = s.scalars(select(JobCheckpoint).filter_by(
            worker="ollama_extraction", key="last"
        )).one_or_none()
        heartbeat = s.get(WorkerHeartbeat, "ollama_extraction")
    return {
        "enabled": enabled, "reachable": reachable, "installed_models": installed,
        "models": models, "news_processing": "ollama" if news_ready else "rule_based",
        "worker_status": heartbeat.status.value if heartbeat else None,
        "last_batch": checkpoint.state if checkpoint else None,
        "last_batch_at": checkpoint.updated_at.replace(tzinfo=timezone.utc).isoformat()
        if checkpoint else None,
    }


@router.get("/api/research/shortlist")
def research_shortlist(country: str | None = None, limit: int = Query(12, ge=1, le=15)) -> dict:
    from apex.api.main import _score_rows
    from apex.research.shortlist import CANDIDATE_LIMIT, market_shortlist

    markets = [market_code(country)] if country else list(MARKETS)
    now = datetime.now(timezone.utc)
    results = []
    for i, market in enumerate(markets):
        quota = (limit + len(markets) - i - 1) // len(markets)
        if quota == 0:
            continue
        def scored_candidates(provider_symbol=None):
            states = (OpportunityState.CONFIRMED_SETUP, OpportunityState.SETUP_FORMING)
            return _score_rows(market, CANDIDATE_LIMIT, True, states,
                               equities_only=True, include_evidence=True,
                               provider_symbol=provider_symbol)

        results.append(market_shortlist(market, now, quota, scored_candidates))
    return {"limit": limit, "generated_at": now.isoformat(), "markets": results}


@router.get("/api/company/{symbol}")
def company(symbol: str, market: str = "IN", live: bool = False) -> dict:
    import os
    from apex.analysis import fundamentals as fund_mod
    from apex.api.main import list_signals, security_detail
    from apex.intelligence.insider import ingest_pledge_data, pledge_history
    from apex.intelligence.ownership import (
        latest_ownership,
        record_shareholding,
        record_shareholding_detail,
        record_us_ownership,
    )
    from apex.research.verdict import latest_verdict

    code = market_code(market)
    with SessionLocal() as s:
        sec = _find_security(s, symbol, code)
        watchlist = _default_watchlist(s)
        watched = bool(watchlist and any(
            item.security_id == sec.security_id for item in watchlist.items
        ))

    allow_live = live and not os.environ.get("PYTEST_CURRENT_TEST")
    detail = security_detail(sec.security_id)
    if allow_live and not detail.get("latest_fundamentals"):
        try:
            fund_mod.snapshot_security(sec)
            detail = security_detail(sec.security_id)
        except Exception:  # noqa: BLE001
            pass

    own = latest_ownership(sec.symbol, market=code)
    if allow_live and own is None:
        try:
            if code == "IN":
                record_shareholding(sec.symbol, market=code)
                record_shareholding_detail(sec.symbol, market=code)
                ingest_pledge_data(market=code, symbols=[sec.symbol])
            else:
                record_us_ownership(sec.symbol, market=code)
            own = latest_ownership(sec.symbol, market=code)
        except Exception:  # noqa: BLE001
            pass

    pledges = pledge_history(sec.symbol, market=code)
    price = _stored_price(sec)
    price["live_quote"] = market_monitor.security_quote(code, sec.yf_symbol) if allow_live else None
    return {
        **detail, "watched": watched, "price": price, "score": detail["latest_score"],
        "fundamentals": (detail["latest_fundamentals"] or {}).get("metrics", {}),
        "ownership": own,
        "pledges": pledges,
        "signals": list_signals(security_id=sec.security_id, limit=12),
        "verdict": latest_verdict(sec.symbol, market=code),
    }


@router.get("/api/rankings")
def api_rankings(
    market: str = "IN",
    category: str = "horizon:20d",
    limit: int = Query(50, ge=1, le=200),
) -> dict:
    """Multi-horizon & category market-wide stock rankings."""
    from apex.models import StockRanking
    from apex.research.rankings import CATEGORIES, HORIZON_MAP

    code = market_code(market)
    cat = category.strip()
    if ":" in cat:
        prefix, sub = cat.split(":", 1)
    elif cat in HORIZON_MAP.values() or cat in HORIZON_MAP:
        prefix, sub = "horizon", HORIZON_MAP.get(cat, cat)
    else:
        prefix, sub = "category", cat

    task_name = f"rank_{prefix}" if prefix == "horizon" else f"cat_{sub}"
    hor = sub if prefix == "horizon" else "20d"

    with SessionLocal() as s:
        latest_dt = s.execute(
            select(func.max(StockRanking.as_of_date)).where(
                StockRanking.market == code,
                StockRanking.task == task_name,
                StockRanking.horizon == hor,
            )
        ).scalar()
        rows = []
        if latest_dt is not None:
            rows = s.execute(
                select(StockRanking)
                .where(
                    StockRanking.market == code,
                    StockRanking.task == task_name,
                    StockRanking.horizon == hor,
                    StockRanking.as_of_date == latest_dt,
                )
                .order_by(StockRanking.rank)
                .limit(limit)
            ).scalars().all()
        items = [
            {
                "rank": r.rank,
                "symbol": r.symbol,
                "market": r.market,
                "score": r.score,
                "p_outperform": r.p_outperform,
                "regime": r.regime,
                "n_scored": r.n_scored,
                "as_of": str(r.as_of_date),
                "model_version": r.model_version,
            }
            for r in rows
        ]
    return {
        "market": code,
        "category": f"{prefix}:{sub}",
        "as_of": str(latest_dt) if latest_dt else None,
        "available_horizons": list(HORIZON_MAP.items()),
        "available_categories": list(CATEGORIES),
        "items": items,
    }


@router.get("/api/ml/leaderboard")
def api_ml_leaderboard(market: str | None = None, limit: int = Query(30, ge=1, le=100)) -> dict:
    """Out-of-sample model benchmark leaderboard from ModelRun + DirectionEval."""
    from apex.models import DirectionEval, ModelRegistry, ModelRun

    code = market_code(market) if market else None
    with SessionLocal() as s:
        q = select(ModelRun).order_by(ModelRun.created_at.desc()).limit(limit)
        if code:
            q = q.where(ModelRun.universe.like(f"{code}%"))
        runs = s.execute(q).scalars().all()
        evals = s.execute(
            select(DirectionEval).order_by(DirectionEval.as_of_date.desc()).limit(10)
        ).scalars().all()
        reg = s.execute(select(ModelRegistry)).scalars().all()

    return {
        "runs": [
            {
                "run_id": r.run_id,
                "model_name": r.model_name,
                "task": r.task,
                "kind": r.kind,
                "horizon": r.horizon,
                "universe": r.universe,
                "metrics": r.metrics,
                "feature_set_version": r.feature_set_version,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in runs
        ],
        "direction_evals": [
            {
                "market": e.market,
                "horizon": e.horizon,
                "as_of": str(e.as_of_date),
                "n_resolved": e.n_resolved,
                "metrics": e.metrics,
            }
            for e in evals
        ],
        "registry": [
            {"name": m.name, "version": m.version, "kind": m.kind, "status": m.status, "metrics": m.metrics}
            for m in reg
        ],
    }


@router.get("/api/pit/coverage")
def api_pit_coverage() -> dict:
    """Point-in-time feature store & data coverage report."""
    from apex.ml import pit_store

    return pit_store.pit_coverage_report()


@router.get("/api/alpha-lab")
def api_alpha_lab(market: str | None = None, limit: int = Query(40, ge=1, le=100)) -> dict:
    """Alpha discovery candidates, experiments & decay health."""
    from apex.research import alpha_lab

    code = market_code(market) if market else None
    return alpha_lab.lab_summary(market=code, limit=limit)


@router.post("/api/alpha-lab/run", status_code=202)
def api_alpha_lab_run(background: BackgroundTasks) -> dict:
    """Trigger the autonomous alpha discovery worker in the background."""
    return run_worker("alpha_discovery", background)


@router.get("/api/graph/company/{symbol}")
def api_company_graph(symbol: str, market: str = "IN") -> dict:
    """Temporal financial knowledge graph neighborhood for a company."""
    from apex.intelligence.knowledge_graph import company_subgraph

    return company_subgraph(symbol, market=market_code(market))


@router.get("/api/portfolio/simulate")
def api_portfolio_simulate(
    market: str = "IN",
    category: str = "horizon:20d",
    top_k: int = Query(10, ge=2, le=30),
) -> dict:
    """Simulate inverse-volatility risk & sector exposure over top ranked stocks."""
    from apex.research.portfolio_sim import simulate_ranked_portfolio

    return simulate_ranked_portfolio(market_code(market), category=category, top_k=top_k)


@router.get("/api/champion")
def api_champion(market: str = "IN") -> dict:
    """Empirical regime/OOF model weights and champion-challenger status."""
    from apex.research import champion

    code = market_code(market)
    return {
        "weights": champion.adaptive_model_weights(market=code),
        "governance": champion.evaluate_champion_challenger(market=code),
    }


@router.get("/api/surveillance")
def api_surveillance(market: str | None = None, days: int = Query(14, ge=1, le=90)) -> dict:
    """Public-disclosure insider clusters & unusual volume/price key moments."""
    from apex.intelligence.surveillance import scan_key_moments

    code = market_code(market) if market else None
    return scan_key_moments(market=code, days=days, limit=30)
