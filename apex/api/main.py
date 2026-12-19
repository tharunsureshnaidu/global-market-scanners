"""APEX FastAPI app — dashboard + JSON API."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from sqlalchemy import desc, func, select

from apex.api import operations
from apex.db import SessionLocal
from apex.models import (
    Alert,
    AssetType,
    Document,
    Event,
    EventSecurity,
    FundamentalSnapshot,
    Hypothesis,
    Issuer,
    ListingStatus,
    NewsItem,
    OpportunityState,
    Prediction,
    RecommendationSnapshot,
    PredictionOutcome,
    PredictionStatus,
    PolicyExposure,
    RegimeHistory,
    Relationship,
    Security,
    Signal,
    SignalScore,
    Watchlist,
    WatchlistItem,
)
from apex.workers.health import health_report

app = FastAPI(title="APEX", version="0.1.0")

app.include_router(operations.router)


def _yf_ticker(symbol: str, country: str) -> str:
    """Normalize to a yfinance symbol — strips a redundant .NS/.BO the
    caller may already have appended, then adds the IN suffix."""
    sym = symbol.strip().upper()
    for suf in (".NS", ".BO"):
        if sym.endswith(suf):
            sym = sym[: -len(suf)]
            break
    return f"{sym}.NS" if country == "IN" else sym


def _ser(sec: Security | None) -> dict[str, Any] | None:
    if sec is None:
        return None
    return {
        "security_id": sec.security_id,
        "symbol": sec.symbol,
        "name": sec.name,
        "country": sec.country,
        "exchange": sec.exchange,
        "asset_type": sec.asset_type.value,
        "segment": sec.segment.value,
        "sector": sec.sector,
        "industry": sec.industry,
        "currency": sec.currency,
        "status": sec.status.value,
    }


@app.get("/health")
def health() -> dict:
    return {**health_report(), "engine": operations.engine()}


@app.get("/api/overview")
def overview(country: str | None = None) -> dict:
    cutoff = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(hours=24)
    code = operations.market_code(country) if country else None
    listings = select(func.count()).select_from(Security).where(Security.status == ListingStatus.ACTIVE)
    events = select(func.count()).select_from(Event)
    def security_count(model):
        query = select(func.count()).select_from(model)
        if code:
            query = query.join(Security, model.security_id == Security.security_id).where(
                Security.country == code
            )
        return query
    if code:
        listings = listings.where(Security.country == code)
        events = events.where(Event.country == code)
    with SessionLocal() as s:
        counts = {
            "securities": s.scalar(listings),
            "events": s.scalar(events),
            "scores": s.scalar(security_count(SignalScore)),
            "predictions": s.scalar(security_count(Prediction)),
            "signals_24h": s.scalar(security_count(Signal).where(Signal.available_at >= cutoff)),
            "alerts": s.scalar(select(func.count()).select_from(Alert)),
        }
    return {"counts": counts, "health_ok": health_report()["ok"]}


@app.get("/api/securities")
def securities(
    q: str = "",
    country: str | None = None,
    limit: int = Query(50, le=500),
) -> list[dict]:
    with SessionLocal() as s:
        query = select(Security).where(
            Security.status == ListingStatus.ACTIVE)
        if country:
            query = query.where(Security.country == country.upper())
        if q:
            like = f"%{q.upper()}%"
            query = query.where(
                (Security.symbol.ilike(like)) | (Security.name.ilike(f"%{q}%"))
            )
        rows = s.execute(query.limit(limit)).scalars().all()
        return [_ser(r) for r in rows if r]


@app.get("/api/events")
def events(
    country: str | None = None,
    event_type: str | None = None,
    min_materiality: float = 0.0,
    limit: int = Query(50, le=200),
) -> list[dict]:
    with SessionLocal() as s:
        q = select(Event).order_by(desc(Event.created_at)).limit(limit * 3)
        rows = s.execute(q).scalars().all()
        out = []
        for ev in rows:
            if ev.materiality < min_materiality:
                continue
            if event_type and ev.event_type.value != event_type:
                continue
            secs = [
                {"symbol": sec.symbol, "security_id": sec.security_id}
                for _, sec in [
                    (es, s.get(Security, es.security_id))
                    for es in s.query(EventSecurity).filter_by(event_id=ev.event_id).all()
                ] if sec
            ]
            if country and ev.country and ev.country != country.upper():
                continue
            out.append({
                "event_id": ev.event_id,
                "type": ev.event_type.value,
                "headline": ev.headline,
                "summary": ev.summary[:500],
                "country": ev.country,
                "sector": ev.sector,
                "materiality": ev.materiality,
                "confidence": ev.confidence,
                "sentiment": ev.sentiment,
                "direction": ev.direction,
                "source_tier": ev.source_tier.value,
                "verification": ev.verification.value,
                "published_at": ev.published_at.isoformat() if ev.published_at else None,
                "securities": secs[:10],
            })
            if len(out) >= limit:
                break
        return out


# ---------------------------------------------------------------------------
# Intelligence platform
# ---------------------------------------------------------------------------


@app.get("/api/intelligence/summary")
def intelligence_summary(market: str | None = None,
                         hours: int = 48,
                         symbols: str | None = None) -> dict:
    """'What changed?' — grouped recent verified events."""
    from apex.intelligence.briefing_intel import intelligence_summary as _sum
    syms = [x.strip().upper() for x in symbols.split(",") if x.strip()] \
        if symbols else None
    return _sum(hours=hours, market=market, symbols=syms)


@app.get("/api/intelligence/events")
def intelligence_events(
    market: str | None = None,
    event_type: str | None = None,
    event_group: str | None = None,
    min_materiality: float = 0.0,
    verified_only: bool = False,
    limit: int = Query(50, le=200),
) -> list[dict]:
    """Intelligence feed — events with provenance fields."""
    with SessionLocal() as s:
        q = select(Event).order_by(desc(Event.created_at)).limit(limit * 3)
        rows = s.execute(q).scalars().all()
        out = []
        for ev in rows:
            if ev.materiality < min_materiality:
                continue
            if market and ev.country and ev.country != market.upper():
                continue
            if event_type and ev.event_type.value != event_type:
                continue
            if verified_only and ev.verification not in (
                    "multi_source", "officially_confirmed"):
                continue
            secs = []
            for es in s.query(EventSecurity).filter_by(
                    event_id=ev.event_id).all():
                sec = s.get(Security, es.security_id)
                if sec:
                    secs.append({"symbol": sec.symbol,
                                 "role": es.role})
            out.append({
                "event_id": ev.event_id, "type": ev.event_type.value,
                "headline": ev.headline, "summary": ev.summary[:400],
                "country": ev.country, "sector": ev.sector,
                "materiality": ev.materiality,
                "confidence": ev.confidence, "sentiment": ev.sentiment,
                "direction": ev.direction,
                "source_tier": ev.source_tier.value,
                "verification": ev.verification.value,
                "published_at": ev.published_at.isoformat()
                if ev.published_at else None,
                "event_date": ev.event_date.isoformat()
                if ev.event_date else None,
                "securities": secs[:10],
                "evidence": ev.evidence,
            })
            if len(out) >= limit:
                break
        return out


@app.get("/api/intelligence/ownership/{symbol}")
def intelligence_ownership(symbol: str, market: str = "IN") -> dict:
    """Latest shareholding snapshot + QoQ deltas + stored history."""
    from apex.intelligence.ownership import latest_ownership
    from apex.models import OwnershipSnapshot
    with SessionLocal() as s:
        hist = s.execute(select(OwnershipSnapshot).where(
            OwnershipSnapshot.symbol == symbol.upper(),
            OwnershipSnapshot.market == market.upper())
            .order_by(OwnershipSnapshot.pattern_date.desc())
            .limit(8)).scalars().all()
    return {
        "latest": latest_ownership(symbol, market=market),
        "history": [{
            "pattern_date": str(h.pattern_date),
            "promoter_pct": h.promoter_pct,
            "promoter_pledged_pct": h.promoter_pledged_pct,
            "fii_pct": h.fii_pct, "dii_pct": h.dii_pct,
            "public_pct": h.public_pct, "others_pct": h.others_pct,
            "source": h.source,
        } for h in hist],
    }


@app.get("/api/intelligence/transactions/{symbol}")
def intelligence_transactions(symbol: str, market: str = "IN",
                             limit: int = Query(50, le=200)) -> list[dict]:
    """Bulk/block deal + insider events touching a symbol."""
    from apex.models import EventType as _ET
    deal_types = [_ET.BULK_DEAL.value, _ET.BLOCK_DEAL.value,
                  _ET.INSIDER_BUY.value, _ET.INSIDER_SELL.value,
                  _ET.PROMOTER_BUY.value, _ET.PROMOTER_SELL.value,
                  _ET.SHARE_PLEDGE.value, _ET.PLEDGE_REDUCTION.value]
    with SessionLocal() as s:
        q = (select(Event, EventSecurity)
             .join(EventSecurity, EventSecurity.event_id == Event.event_id)
             .join(Security, EventSecurity.security_id == Security.security_id)
             .where(Security.symbol == symbol.upper(),
                    Event.event_type.in_(deal_types))
             .order_by(desc(Event.created_at)).limit(limit))
        out = []
        for ev, es in s.execute(q).all():
            out.append({
                "event_id": ev.event_id, "type": ev.event_type.value,
                "headline": ev.headline,
                "materiality": ev.materiality,
                "direction": ev.direction,
                "verification": ev.verification.value,
                "published_at": ev.published_at.isoformat()
                if ev.published_at else None,
                "event_date": ev.event_date.isoformat()
                if ev.event_date else None,
                "evidence": ev.evidence,
            })
        return out


@app.get("/api/intelligence/insider/summary")
def intelligence_insider_summary(days: int = Query(7, le=90),
                                 market: str = "IN") -> dict:
    """Market-wide insider buy/sell + pledge activity digest."""
    from apex.intelligence.insider import insider_summary
    return insider_summary(days=days, market=market)


@app.get("/api/intelligence/insider/{symbol}")
def intelligence_insider(symbol: str, market: str = "IN",
                         days: int = Query(365, le=1825)) -> dict:
    """Insider-trading & pledge-change events for one symbol."""
    from apex.intelligence.insider import insider_history, pledge_history
    return {"symbol": symbol.upper(), "events": insider_history(
                symbol, days=days, market=market),
            "pledges": pledge_history(symbol, market=market)}


# --- event-type outcome statistics ----------------------------------------


@app.get("/api/intelligence/event-stats")
def intelligence_event_stats(market: str = "IN",
                             horizon_days: int = Query(10, le=60),
                             lookback_days: int = Query(270, le=730)) -> dict:
    """Measured post-event abnormal returns per event type.

    ``usable=false`` rows are persisted but must be treated as
    insufficient-sample — consumers abstain on them honestly.
    """
    from apex.intelligence.event_stats import latest_stats
    return latest_stats(market, horizon_days=horizon_days,
                        lookback_days=lookback_days)


@app.get("/api/intelligence/event-stats/{symbol}")
def intelligence_event_stats_symbol(
        symbol: str, market: str = "IN",
        recent_days: int = Query(10, le=60)) -> dict:
    """Recent events + measured type-level effects for one symbol."""
    from apex.intelligence.event_stats import symbol_event_context
    return symbol_event_context(market, symbol, recent_days=recent_days)


@app.post("/api/intelligence/event-stats/recompute")
def intelligence_event_stats_recompute(payload: dict | None = None) -> dict:
    """Recompute event-type stats now (weekly worker does this too)."""
    from apex.intelligence.event_stats import compute_market_stats
    payload = payload or {}
    markets = payload.get("markets") or ["IN", "US"]
    horizon = int(payload.get("horizon_days", 10))
    lookback = int(payload.get("lookback_days", 270))
    out = {}
    for m in markets:
        try:
            out[m] = compute_market_stats(m, horizon_days=horizon,
                                          lookback_days=lookback)
        except Exception as exc:  # noqa: BLE001
            out[m] = {"error": str(exc)[:200]}
    return out


# --- Collective investment verdicts ---------------------------------------


@app.get("/api/intelligence/verdicts")
def verdicts_summary(market: str = "IN", days: int = 7) -> dict:
    """Recent verdict distribution across assessed securities."""
    from apex.research.verdict import verdict_summary
    return verdict_summary(market, days=days)


@app.get("/api/intelligence/verdict/{symbol}")
def verdict_get(symbol: str, market: str = "IN",
                horizon: str = "swing",
                assess: bool = False) -> dict:
    """Latest persisted verdict; ``?assess=true`` re-assesses now."""
    from apex.research.verdict import assess_security, latest_verdict
    if assess:
        return assess_security(symbol, market, horizon=horizon,
                               persist=True)
    out = latest_verdict(symbol, market, horizon=horizon)
    if out is None:
        return {"error": "no verdict", "symbol": symbol,
                "hint": "POST /api/intelligence/verdict/assess"}
    return out


@app.post("/api/intelligence/verdict/assess")
def verdict_assess(payload: dict) -> dict:
    """Run the collective verdict engine for one security."""
    from apex.research.verdict import assess_security
    return assess_security(
        payload.get("symbol", ""), payload.get("market", "IN"),
        horizon=payload.get("horizon", "swing"), persist=True)


# --- IR / newsroom sources -------------------------------------------------


@app.get("/api/intelligence/ir-sources")
def ir_sources(market: str | None = None,
               enabled_only: bool = False) -> list[dict]:
    from apex.intelligence.ir import list_sources
    return list_sources(market=market, enabled_only=enabled_only)


@app.post("/api/intelligence/ir-sources")
def ir_source_register(payload: dict) -> dict:
    """Register an IR/newsroom source.
    body: {symbol, url, market?, kind?: rss|html, name?}"""
    from apex.intelligence.ir import register_source
    symbol = (payload.get("symbol") or "").strip()
    url = (payload.get("url") or "").strip()
    if not symbol or not url.startswith(("http://", "https://")):
        raise HTTPException(400, "symbol and http(s) url required")
    return register_source(
        symbol, url, market=payload.get("market", "IN"),
        name=payload.get("name", ""), kind=payload.get("kind", "html"))


@app.post("/api/intelligence/ir-sources/{source_id}/toggle")
def ir_source_toggle(source_id: str, payload: dict) -> dict:
    from apex.intelligence.ir import set_enabled
    enabled = bool(payload.get("enabled", True))
    if not set_enabled(source_id, enabled):
        raise HTTPException(404, "ir source not found")
    return {"source_id": source_id, "enabled": enabled}


@app.post("/api/intelligence/ir-sources/crawl")
def ir_sources_crawl(market: str | None = None) -> dict:
    """Poll all enabled IR sources now (bounded sequential crawl)."""
    from apex.intelligence.ir import crawl_sources
    return crawl_sources(market=market)


@app.get("/api/intelligence/relationships/{entity_id}")
def intelligence_relationships(entity_id: str) -> dict:
    """Relationship graph edges for a security or issuer id."""
    from apex.models import Issuer
    with SessionLocal() as s:
        sec = s.get(Security, entity_id)
        issuer = s.get(Issuer, entity_id) if sec is None else None
        cond = []
        if sec is not None:
            cond = [(Relationship.from_security_id == sec.security_id) |
                    (Relationship.to_security_id == sec.security_id)]
        elif issuer is not None:
            cond = [(Relationship.from_issuer_id == issuer.issuer_id) |
                    (Relationship.to_issuer_id == issuer.issuer_id)]
        else:
            raise HTTPException(404, "entity not found")
        rows = s.execute(select(Relationship).where(
            cond[0]).limit(100)).scalars().all()
        return {"entity": _ser(sec) if sec else {
            "issuer_id": issuer.issuer_id,
            "name": issuer.name if issuer else entity_id},
            "relationships": [{
                "rel_id": r.rel_id, "rel_type": r.rel_type,
                "direction": r.direction, "mechanism": r.mechanism[:300],
                "confidence": r.confidence, "source": r.source,
                "valid_from": r.valid_from.isoformat()
                if r.valid_from else None,
                "valid_to": r.valid_to.isoformat()
                if r.valid_to else None,
                "evidence": r.evidence} for r in rows]}


@app.get("/api/plugins")
def plugins(plugin_type: str | None = None) -> dict:
    """Capability registry — every declared connector/model/worker/
    strategy/market-adapter with license, coverage, status."""
    from apex.core import plugins as _plugins  # noqa: F401 — seeds registry
    from apex.core.contracts import PluginType, REGISTRY
    pt = None
    if plugin_type:
        try:
            pt = PluginType(plugin_type)
        except ValueError:
            raise HTTPException(400, f"unknown plugin_type {plugin_type!r}")
    ms = REGISTRY.list(pt)
    return {"plugins": [{
        "plugin_id": m.plugin_id, "plugin_type": m.plugin_type.value,
        "name": m.name, "version": m.version,
        "market_coverage": list(m.market_coverage),
        "access_method": m.access_method,
        "auth_required": m.auth_required,
        "license_notes": m.license_notes,
        "refresh_schedule": m.refresh_schedule,
        "status": m.status, "evidence": m.evidence} for m in ms],
        "count": len(ms)}


@app.get("/api/markets")
def markets() -> dict:
    """Market adapters — calendar/tz/currency/session per market."""
    from apex.core import markets as mkt
    return {"markets": [m.as_dict() for m in mkt.list_markets()]}


@app.get("/api/intelligence/source-health")
def intelligence_source_health() -> dict:
    """Worker heartbeats + recent failures — source health view."""
    from apex.models import WorkerFailure, WorkerHeartbeat
    with SessionLocal() as s:
        beats = s.execute(select(WorkerHeartbeat).order_by(
            desc(WorkerHeartbeat.last_run_at))).scalars().all()
        fails = s.execute(select(WorkerFailure).order_by(
            desc(WorkerFailure.failed_at)).limit(10)).scalars().all()
        return {
            "workers": [{
                "worker": b.worker, "status": b.status.value,
                "last_run": b.last_run_at.isoformat()
                if b.last_run_at else None,
                "last_success": b.last_success_at.isoformat()
                if b.last_success_at else None,
                "run_count": b.run_count,
                "last_error": (b.last_error or "")[:200],
            } for b in beats],
            "recent_failures": [{
                "worker": f.worker, "error": (f.error or "")[:200],
                "failed_at": f.failed_at.isoformat()
                if f.failed_at else None,
            } for f in fails],
        }


# ---------------------------------------------------------------------------
# Intelligence orchestrator — investigations
# ---------------------------------------------------------------------------


@app.post("/api/investigations")
def create_investigation(payload: dict) -> dict:
    """Run an orchestrated investigation.

    body: {kind: company|market|event|anomaly|institutional|user,
           query: str, market?: IN|US, symbol?: str,
           budget?: {max_tasks, max_seconds, max_failures}}
    """
    from apex.orchestrator.orchestrator import (
        InvestigationBudget, run_investigation)
    kind = payload.get("kind", "user")
    query = payload.get("query", "")
    if not query and not payload.get("symbol"):
        raise HTTPException(400, "query or symbol required")
    b = payload.get("budget") or {}
    budget = InvestigationBudget(
        max_tasks=int(b.get("max_tasks", 12)),
        max_seconds=float(b.get("max_seconds", 300)),
        max_failures=int(b.get("max_failures", 3)))
    return run_investigation(
        kind, query, market=payload.get("market", "IN"),
        symbol=payload.get("symbol"), budget=budget, persist=True)


@app.get("/api/investigations")
def list_investigations(limit: int = Query(50, le=200)) -> list[dict]:
    from apex.orchestrator.orchestrator import list_investigations as _l
    return _l(limit=limit)


@app.get("/api/investigations/{inv_id}")
def get_investigation(inv_id: str) -> dict:
    from apex.orchestrator.orchestrator import get_investigation as _g
    out = _g(inv_id)
    if out is None:
        raise HTTPException(404, "investigation not found")
    return out


@app.get("/api/capabilities")
def capabilities(category: str | None = None) -> dict:
    """Executable orchestrator capabilities."""
    from apex.orchestrator import capabilities as caps
    return {"capabilities": [{
        "capability_id": c.capability_id, "name": c.name,
        "category": c.category, "description": c.description,
        "markets": list(c.markets)} for c in
        caps.list_capabilities(category)]}


def _score_payload(sc: SignalScore) -> dict:
    signal = (sc.evidence or {}).get("signal") or {}
    return {
        "score": sc.opportunity_score, "state": sc.state.value,
        "components": sc.components, "missing_info": sc.missing_info,
        "regime": sc.regime, "as_of": sc.as_of.isoformat(),
        "price_as_of": signal.get("date"),
    }


@app.get("/api/scores")
def scores(
    country: str | None = None,
    state: str | None = None,
    limit: int = Query(50, ge=1, le=200),
    latest_only: bool = False,
) -> list[dict]:
    try:
        states = (OpportunityState(state.upper()),) if state else ()
    except ValueError:
        return []
    return _score_rows(country, limit, latest_only, states)


def _score_rows(country: str | None, limit: int, latest_only: bool,
                states: tuple[OpportunityState, ...] = (), *,
                equities_only: bool = False, include_evidence: bool = False,
                provider_symbol: str | None = None) -> list[dict]:
    query = select(SignalScore, Security).join(
        Security, SignalScore.security_id == Security.security_id
    )
    if country:
        query = query.where(Security.country == country.upper())
    if equities_only:
        query = query.where(Security.asset_type.in_((AssetType.EQUITY, AssetType.ADR)))
    if provider_symbol:
        reference = Security.provider_refs["yfinance"].as_string()
        query = query.where((reference == provider_symbol) |
                            (reference.is_(None) & (Security.symbol == provider_symbol)))
    if latest_only:
        # Find the latest observation before filtering by state or ranking scores.
        rank = func.row_number().over(
            partition_by=SignalScore.security_id,
            order_by=(SignalScore.as_of.desc(), SignalScore.created_at.desc(),
                      SignalScore.score_id.desc()),
        ).label("recency")
        ranked = query.where(Security.status == ListingStatus.ACTIVE).with_only_columns(
            SignalScore.score_id, rank
        ).subquery()
        query = query.join(ranked, ranked.c.score_id == SignalScore.score_id).where(
            ranked.c.recency == 1
        )
    if states:
        query = query.where(SignalScore.state.in_(states))
    query = query.order_by(SignalScore.opportunity_score.desc(),
                           SignalScore.as_of.desc(), SignalScore.score_id).limit(limit)
    with SessionLocal() as s:
        return [
            {"security_id": sec.security_id, "symbol": sec.symbol,
             "name": sec.name, "country": sec.country, **_score_payload(score),
             **({"evidence": score.evidence} if include_evidence else {})}
            for score, sec in s.execute(query)
        ]


@app.get("/api/predictions")
def predictions(
    status: str | None = None,
    limit: int = Query(50, ge=1, le=200),
    country: str | None = None,
    outcome: str | None = None,
    symbol: str | None = Query(None, max_length=40),
) -> list[dict]:
    from apex.predictions.ledger import HORIZON_DAYS, OUTCOME_METHOD, daily_prediction_rank, forecast_target

    ranked = daily_prediction_rank()
    verified = PredictionOutcome.notes.startswith(OUTCOME_METHOD + " ")
    with SessionLocal() as s:
        q = (
            select(Prediction, PredictionOutcome, Security, ranked.c.daily_rank)
            .join(Security, Prediction.security_id == Security.security_id)
            .join(ranked, ranked.c.prediction_id == Prediction.prediction_id)
            .outerjoin(PredictionOutcome, Prediction.prediction_id == PredictionOutcome.prediction_id)
            .order_by((ranked.c.daily_rank == 1).desc(), desc(Prediction.created_at), Prediction.prediction_id)
            .limit(limit)
        )
        if country:
            q = q.where(Security.country == country.upper())
        if symbol:
            q = q.where(Security.symbol == symbol.strip().upper())
        if status:
            try:
                q = q.where(Prediction.status == PredictionStatus(status.lower()), ranked.c.daily_rank == 1)
            except ValueError as exc:
                raise HTTPException(422, "unknown prediction status") from exc
        if outcome in {"hit", "miss"}:
            q = q.where(ranked.c.daily_rank == 1, verified, PredictionOutcome.hit.is_(outcome == "hit"))
        elif outcome:
            raise HTTPException(422, "outcome must be hit or miss")
        rows = s.execute(q).all()
    results = []
    for p, o, sec, daily_rank in rows:
        confirmed = bool(daily_rank == 1 and o and (o.notes or "").startswith(OUTCOME_METHOD + " "))
        window = o.notes.split()[1:] if confirmed else []
        label = ("hit" if o.hit else "miss") if confirmed and o.hit is not None else None
        if not label:
            label = ("no_direction" if confirmed else "legacy_unverified") if o else p.status.value
        if daily_rank > 1:
            label = "duplicate"
        results.append({
            "prediction_id": p.prediction_id, "symbol": sec.symbol, "country": sec.country,
            "model": p.model_name, "model_version": p.model_version, "horizon": p.horizon,
            "horizon_sessions": HORIZON_DAYS.get(p.horizon),
            "expected_return": p.expected_return, "probability": p.probability,
            "target": forecast_target(p.model_name), "status": p.status.value, "outcome": label,
            "created_at": p.created_at.isoformat(), "resolve_by": p.resolve_by.isoformat(),
            "actual_return": o.actual_return if confirmed else None,
            "benchmark_return": o.benchmark_return if confirmed else None,
            "excess_return": o.excess_return if confirmed else None,
            "hit": o.hit if confirmed else None,
            "entry_date": window[0] if len(window) == 2 else None,
            "exit_date": window[1] if len(window) == 2 else None,
        })
    return results


@app.get("/api/briefing")
def briefing(market: str = "IN", horizon: str = "20d") -> dict:
    """Latest persisted morning-briefing snapshot for a market.

    Returns the full briefing payload (verdict, recommendation or
    NO_RECOMMENDATION gate funnel + near-misses) or 404 when the
    worker has not run yet.
    """
    country = "IN" if market.lower() in {"india", "in"} else "US"
    with SessionLocal() as s:
        snap = s.execute(
            select(RecommendationSnapshot)
            .where(RecommendationSnapshot.market == country,
                   RecommendationSnapshot.task == "morning_briefing",
                   RecommendationSnapshot.horizon == horizon)
            .order_by(desc(RecommendationSnapshot.as_of_date),
                      desc(RecommendationSnapshot.created_at))
            .limit(1)).scalar_one_or_none()
    if snap is None:
        raise HTTPException(404, "no briefing snapshot yet")
    payload = snap.payload or {}
    body = payload.get("briefing") or payload
    return {
        **body,
        "snapshot_id": snap.snapshot_id,
        "snapshot_date": str(snap.as_of_date),
        "saved_at": snap.created_at.replace(tzinfo=timezone.utc).isoformat(),
        "as_of": body.get("as_of"),
        "market": country,
        "horizon": horizon,
    }


@app.get("/api/regime")
def regime(country: str | None = None, latest_only: bool = False) -> list[dict]:
    query = select(RegimeHistory)
    if country:
        query = query.where(RegimeHistory.market == operations.market_code(country))
    if latest_only:
        latest = select(RegimeHistory.market, func.max(RegimeHistory.as_of).label("day")).group_by(
            RegimeHistory.market
        ).subquery()
        query = query.join(latest, (latest.c.market == RegimeHistory.market)
                           & (latest.c.day == RegimeHistory.as_of))
    with SessionLocal() as s:
        rows = s.scalars(query.order_by(RegimeHistory.as_of.desc(), RegimeHistory.market).limit(30)).all()
        return [
            {
                "market": r.market,
                "as_of": r.as_of.isoformat(),
                "regime": r.regime.value,
                "confidence": r.confidence,
                "price_as_of": (r.metrics or {}).get("price_as_of"),
                "benchmark": (r.metrics or {}).get("benchmark"),
            }
            for r in rows
        ]


@app.get("/api/workers")
def workers() -> dict:
    """Worker heartbeats + system resource snapshot (spec dashboard #26)."""
    return health()


@app.get("/api/universe")
def universe() -> dict:
    """Coverage by country/exchange/segment — honest gaps included."""
    with SessionLocal() as s:
        rows = s.execute(
            select(
                Security.country,
                Security.exchange,
                Security.status,
                func.count(),
            ).group_by(Security.country, Security.exchange, Security.status)
        ).all()
    out = [
        {"country": c, "exchange": e, "status": st, "count": n}
        for c, e, st, n in rows
    ]
    return {"coverage": out}


@app.get("/api/documents")
def documents(
    security_id: str | None = None,
    kind: str | None = None,
    limit: int = Query(50, le=200),
) -> list[dict]:
    """Filing/document explorer (spec dashboard #12)."""
    with SessionLocal() as s:
        q = select(Document).order_by(desc(Document.retrieved_at)).limit(limit)
        if security_id:
            q = q.where(Document.security_id == security_id)
        if kind:
            q = q.where(Document.kind == kind)
        rows = s.execute(q).scalars().all()
        return [
            {
                "doc_id": d.doc_id,
                "security_id": d.security_id,
                "kind": d.kind,
                "source": d.source,
                "title": d.title,
                "url": d.url,
                "published_at": d.published_at.isoformat() if d.published_at else None,
                "retrieved_at": d.retrieved_at.isoformat(),
            }
            for d in rows
        ]


@app.get("/api/predictions/metrics")
def prediction_metrics(country: str | None = None, symbol: str | None = Query(None, max_length=40)) -> dict:
    """Ledger counts and scores for completed forecast windows."""
    from apex.predictions.ledger import ledger_metrics

    return ledger_metrics(country.upper() if country else None, symbol=symbol)


@app.get("/api/securities/{security_id}")
def security_detail(security_id: str) -> dict:
    """Company research page payload (spec dashboard #8-11, 13)."""
    with SessionLocal() as s:
        sec = s.get(Security, security_id)
        if sec is None:
            raise HTTPException(404, "security not found")
        issuer = s.get(Issuer, sec.issuer_id) if sec.issuer_id else None
        latest_score = s.execute(
            select(SignalScore)
            .where(SignalScore.security_id == security_id)
            .order_by(desc(SignalScore.as_of), desc(SignalScore.created_at),
                      desc(SignalScore.score_id))
            .limit(1)
        ).scalar_one_or_none()
        latest_fund = s.execute(
            select(FundamentalSnapshot)
            .where(FundamentalSnapshot.security_id == security_id)
            .order_by(desc(FundamentalSnapshot.period_end))
            .limit(1)
        ).scalar_one_or_none()
        evs = s.execute(
            select(Event, EventSecurity)
            .join(EventSecurity, Event.event_id == EventSecurity.event_id)
            .where(EventSecurity.security_id == security_id)
            .order_by(desc(Event.created_at))
            .limit(20)
        ).all()
        docs = s.execute(
            select(Document)
            .where(Document.security_id == security_id)
            .order_by(desc(Document.retrieved_at))
            .limit(20)
        ).scalars().all()
        preds = s.execute(
            select(Prediction, PredictionOutcome)
            .outerjoin(
                PredictionOutcome,
                Prediction.prediction_id == PredictionOutcome.prediction_id,
            )
            .where(Prediction.security_id == security_id)
            .order_by(desc(Prediction.created_at))
            .limit(20)
        ).all()
    return {
        "security": _ser(sec),
        "issuer": {"issuer_id": issuer.issuer_id, "name": issuer.name}
        if issuer else None,
        "latest_score": {
            **_score_payload(latest_score),
            "evidence": latest_score.evidence,
        } if latest_score else None,
        "latest_fundamentals": {
            "period_end": latest_fund.period_end.isoformat(),
            "metric_set": latest_fund.metric_set,
            "metrics": latest_fund.metrics,
            "source": latest_fund.source,
        } if latest_fund else None,
        "events": [
            {
                "event_id": ev.event_id,
                "type": ev.event_type.value,
                "headline": ev.headline,
                "materiality": ev.materiality,
                "confidence": ev.confidence,
                "direction": ev.direction,
                "created_at": ev.created_at.isoformat(),
            }
            for ev, _ in evs
        ],
        "documents": [
            {
                "doc_id": d.doc_id, "kind": d.kind, "title": d.title,
                "url": d.url, "source": d.source,
                "retrieved_at": d.retrieved_at.isoformat(),
            }
            for d in docs
        ],
        "predictions": [
            {
                "prediction_id": p.prediction_id,
                "model": p.model_name,
                "horizon": p.horizon,
                "expected_return": p.expected_return,
                "probability": p.probability,
                "status": p.status.value,
                "created_at": p.created_at.isoformat(),
                "actual_return": o.actual_return if o else None,
                "hit": o.hit if o else None,
            }
            for p, o in preds
        ],
    }


@app.get("/api/alerts")
def alerts(
    unacknowledged_only: bool = False,
    limit: int = Query(50, le=200),
) -> list[dict]:
    with SessionLocal() as s:
        q = select(Alert).order_by(desc(Alert.created_at)).limit(limit)
        if unacknowledged_only:
            q = q.where(Alert.acknowledged == False)  # noqa: E712
        rows = s.execute(q).scalars().all()
        return [
            {
                "alert_id": a.alert_id,
                "kind": a.kind,
                "severity": a.severity.value,
                "title": a.title,
                "created_at": a.created_at.isoformat(),
                "acknowledged": a.acknowledged,
                "payload": a.payload,
            }
            for a in rows
        ]


@app.post("/api/alerts/{alert_id}/ack")
def ack_alert(alert_id: str) -> dict:
    with SessionLocal() as s:
        a = s.get(Alert, alert_id)
        if a is None:
            raise HTTPException(404, "alert not found")
        a.acknowledged = True
        s.commit()
        return {"ok": True}


# ---------------------------------------------------------------------------
# Discovery endpoints (spec §6 screens surfaced as API)
# ---------------------------------------------------------------------------


@app.get("/api/discovery/opportunities")
def discovery_opportunities(
    country: str | None = None,
    state: str | None = None,
    limit: int = Query(50, le=200),
) -> list[dict]:
    """Unified ranked opportunity list — latest scores per security."""
    return scores(country=country, state=state, limit=limit)


@app.get("/api/discovery/unusual-activity")
def discovery_unusual(
    country: str = "US",
    limit: int = Query(2000, le=10000),
) -> dict:
    """Volume/price anomaly scan over the parquet store (on-demand, slow)."""
    from apex.analysis import anomaly

    rows = anomaly.scan_country(country.upper(), limit=limit)
    return {"country": country.upper(), "count": len(rows), "results": rows[:200]}


@app.get("/api/discovery/growth-inflections")
def discovery_growth(
    country: str = "IN",
    limit: int = Query(10, le=50),
) -> dict:
    """Growth-inflection scan — quarterly fundamental acceleration.

    Slow: one yfinance fundamentals call per symbol. Runs over the top-N
    securities by latest opportunity score to stay bounded on a laptop.
    """
    from apex.analysis import growth

    with SessionLocal() as s:
        q = (
            select(Security)
            .where(Security.country == country.upper())
            .where(Security.status == ListingStatus.ACTIVE)
            .limit(limit * 4)
        )
        secs = s.execute(q).scalars().all()[: limit * 2]
    out = []
    for sec in secs[:limit]:
        try:
            res = growth.analyze_security(sec.yf_symbol)
            if "error" not in res:
                out.append({
                    "symbol": sec.symbol, "name": sec.name,
                    "exchange": sec.exchange, **res,
                })
        except Exception:  # noqa: BLE001
            continue
    out.sort(key=lambda r: r.get("growth_inflection_score", 0), reverse=True)
    return {"country": country.upper(), "count": len(out), "results": out}


# ---------------------------------------------------------------------------
# Signals — common signal interface (spec Phase 8)
# ---------------------------------------------------------------------------


@app.get("/api/signals")
def list_signals(
    security_id: str | None = None,
    signal_type: str | None = None,
    limit: int = Query(100, le=1000),
    country: str | None = None,
) -> list[dict]:
    with SessionLocal() as s:
        q = (
            select(Signal, Security.symbol, Security.country)
            .outerjoin(Security, Security.security_id == Signal.security_id)
            .order_by(desc(Signal.available_at)).limit(limit)
        )
        if country:
            q = q.where(Security.country == country.upper())
        if security_id:
            q = q.where(Signal.security_id == security_id)
        if signal_type:
            q = q.where(Signal.signal_type == signal_type)
        rows = s.execute(q).all()
        return [
            {
                "signal_id": r.signal_id,
                "security_id": r.security_id,
                "symbol": symbol, "country": market,
                "signal_type": r.signal_type,
                "direction": r.direction,
                "signal_value": r.signal_value,
                "confidence": r.confidence,
                "time_horizon": r.time_horizon,
                "observed_at": r.observed_at.isoformat() if r.observed_at else None,
                "available_at": r.available_at.isoformat() if r.available_at else None,
                "source": r.source,
                "model_version": r.model_version,
                "explanation": r.explanation,
                "evidence": r.evidence,
                "risk_flags": r.risk_flags,
            }
            for r, symbol, market in rows
        ]


@app.post("/api/signals/ingest")
def ingest_signals(payload: dict) -> dict:
    """Run a screener screen and store hits as Signal rows.

    Synchronous and slow (screener downloads bars for the universe) — use a
    small `limit`. Criteria/universe names come from `python -m screener screen --help`.
    """
    from apex.integrations.screener_bridge import ingest_screen

    market = str(payload.get("market", "us")).lower()
    criteria = str(payload.get("criteria", "")).strip()
    if not criteria:
        raise HTTPException(400, "criteria required (e.g. 'ema', 'breakout', 'momentum_12_1')")
    limit = int(payload.get("limit", 20))
    universe = str(payload.get("universe", ""))
    return ingest_screen(market=market, criteria=criteria, universe=universe, limit=limit)


# ---------------------------------------------------------------------------
# Strategy registry (spec Phase 8)
# ---------------------------------------------------------------------------


@app.get("/api/strategies")
def list_strategies(family: str | None = None) -> dict:
    from apex.strategies import registry

    if family:
        return {"count": len(registry.by_family(family)),
                "strategies": registry.by_family(family)}
    return registry.registry_summary() | {
        "strategies": list(registry.STRATEGIES.values())
    }


# ---------------------------------------------------------------------------
# Watchlists (spec §19 page 18)
# ---------------------------------------------------------------------------


@app.get("/api/watchlists")
def list_watchlists() -> list[dict]:
    with SessionLocal() as s:
        rows = s.execute(select(Watchlist)).scalars().all()
        return [
            {
                "watchlist_id": w.watchlist_id, "name": w.name,
                "kind": w.kind, "items": len(w.items),
                "created_at": w.created_at.isoformat(),
            }
            for w in rows
        ]


@app.post("/api/watchlists")
def create_watchlist(payload: dict) -> dict:
    name = str(payload.get("name", "")).strip()
    if not name:
        raise HTTPException(400, "name required")
    with SessionLocal() as s:
        w = Watchlist(name=name[:200], kind=str(payload.get("kind", "manual"))[:40])
        s.add(w)
        s.commit()
        return {"watchlist_id": w.watchlist_id, "name": w.name}


@app.post("/api/watchlists/{watchlist_id}/items")
def add_watchlist_item(watchlist_id: str, payload: dict) -> dict:
    symbol = str(payload.get("symbol", "")).strip().upper()
    country = str(payload.get("country", "US")).upper()
    with SessionLocal() as s:
        w = s.get(Watchlist, watchlist_id)
        if w is None:
            raise HTTPException(404, "watchlist not found")
        sec = s.execute(
            select(Security).where(Security.symbol == symbol)
            .where(Security.country == country).limit(1)
        ).scalar_one_or_none()
        if sec is None:
            raise HTTPException(404, f"security not found: {symbol} ({country})")
        existing = s.execute(
            select(WatchlistItem).where(
                WatchlistItem.watchlist_id == watchlist_id,
                WatchlistItem.security_id == sec.security_id,
            )
        ).scalar_one_or_none()
        if existing:
            return {"ok": True, "duplicate": True}
        s.add(WatchlistItem(
            watchlist_id=watchlist_id, security_id=sec.security_id,
            note=str(payload.get("note", ""))[:2000],
        ))
        s.commit()
        return {"ok": True}


@app.get("/api/watchlists/{watchlist_id}/items")
def watchlist_items(watchlist_id: str) -> list[dict]:
    with SessionLocal() as s:
        w = s.get(Watchlist, watchlist_id)
        if w is None:
            raise HTTPException(404, "watchlist not found")
        return [
            {
                "security_id": i.security_id, "note": i.note,
                "added_at": i.added_at.isoformat(),
                "security": _ser(s.get(Security, i.security_id)),
            }
            for i in w.items
        ]


@app.delete("/api/watchlists/{watchlist_id}/items/{security_id}")
def remove_watchlist_item(watchlist_id: str, security_id: str) -> dict:
    with SessionLocal() as s:
        item = s.execute(
            select(WatchlistItem).where(
                WatchlistItem.watchlist_id == watchlist_id,
                WatchlistItem.security_id == security_id,
            )
        ).scalar_one_or_none()
        if item is None:
            raise HTTPException(404, "item not found")
        s.delete(item)
        s.commit()
        return {"ok": True}


@app.get("/api/news")
def news_feed(
    country: str | None = None,
    limit: int = Query(50, le=200),
) -> list[dict]:
    """Raw news feed (pre-event-extraction items included)."""
    with SessionLocal() as s:
        q = select(NewsItem).order_by(desc(NewsItem.retrieved_at)).limit(limit)
        rows = s.execute(q).scalars().all()
        out = []
        for it in rows:
            cls = it.classification or {}
            if country and cls.get("market") not in {None, country.upper()} \
                    and cls.get("country") not in {None, country.upper()}:
                continue
            out.append({
                "item_id": it.item_id, "title": it.title,
                "publisher": it.publisher, "feed": it.feed,
                "url": it.url,
                "published_at": it.published_at.isoformat() if it.published_at else None,
                "retrieved_at": it.retrieved_at.isoformat(),
                "source_tier": it.source_tier.value,
                "processed": it.processed,
                "classification": {
                    k: cls.get(k) for k in (
                        "is_financial_news", "event_type", "materiality",
                        "sentiment", "country", "sector",
                    )
                },
            })
            if len(out) >= limit:
                break
        return out


@app.get("/api/relationships/{security_id}")
def relationships(security_id: str) -> list[dict]:
    """Cross-market / governance relationships for one security (spec §12-13)."""
    with SessionLocal() as s:
        rows = s.execute(
            select(Relationship).where(
                (Relationship.from_security_id == security_id)
                | (Relationship.to_security_id == security_id)
            )
        ).scalars().all()
        return [
            {
                "rel_id": r.rel_id, "rel_type": r.rel_type,
                "direction": r.direction, "mechanism": r.mechanism,
                "confidence": r.confidence, "source": r.source,
                "evidence": r.evidence,
            }
            for r in rows
        ]


@app.get("/api/policies")
def policies(security_id: str | None = None) -> list[dict]:
    """Policy exposures (spec §12 macro->policy channel)."""
    with SessionLocal() as s:
        q = select(PolicyExposure)
        if security_id:
            q = q.where(PolicyExposure.security_id == security_id)
        rows = s.execute(q.limit(200)).scalars().all()
        return [
            {
                "exposure_id": e.exposure_id, "security_id": e.security_id,
                "sector": e.sector, "policy": e.policy,
                "direction": e.direction, "source": e.source,
                "evidence": e.evidence,
            }
            for e in rows
        ]


@app.get("/api/governance/{security_id}")
def governance(security_id: str) -> dict:
    """Governance view: fundamentals flags + governance-type events."""
    detail = security_detail(security_id)
    gov_types = {"promoter_buy", "promoter_sell", "insider_buy", "insider_sell",
                 "share_pledge", "pledge_reduction", "mgmt_change",
                 "auditor_resignation", "regulatory_action", "litigation"}
    return {
        "security": detail["security"],
        "fundamentals_flags": (detail.get("latest_fundamentals") or {})
        .get("metrics", {}).get("flags"),
        "governance_events": [
            e for e in detail["events"] if e["type"] in gov_types
        ],
    }


# ---------------------------------------------------------------------------
# Hypothesis registry (Phase 10 — claims are recorded before outcomes)
# ---------------------------------------------------------------------------


@app.get("/api/hypotheses")
def list_hypotheses(status: str | None = None) -> list[dict]:
    with SessionLocal() as s:
        q = select(Hypothesis).order_by(desc(Hypothesis.registered_at))
        if status:
            q = q.where(Hypothesis.status == status)
        rows = s.execute(q.limit(200)).scalars().all()
        return [
            {
                "hypothesis_id": h.hypothesis_id, "name": h.name,
                "statement": h.statement, "mechanism": h.mechanism,
                "universe": h.universe, "horizon": h.horizon,
                "signal_ref": h.signal_ref,
                "failure_conditions": h.failure_conditions,
                "status": h.status, "result": h.result,
                "registered_at": h.registered_at.isoformat(),
                "evaluated_at": h.evaluated_at.isoformat() if h.evaluated_at else None,
            }
            for h in rows
        ]


@app.post("/api/hypotheses")
def register_hypothesis(payload: dict) -> dict:
    name = str(payload.get("name", "")).strip()
    if not name:
        raise HTTPException(400, "name required")
    with SessionLocal() as s:
        h = Hypothesis(
            name=name[:300],
            statement=str(payload.get("statement", "")),
            mechanism=str(payload.get("mechanism", "")),
            universe=str(payload.get("universe", ""))[:120],
            horizon=str(payload.get("horizon", ""))[:40],
            signal_ref=str(payload.get("signal_ref", ""))[:200],
            failure_conditions=str(payload.get("failure_conditions", "")),
        )
        s.add(h)
        s.commit()
        return {"hypothesis_id": h.hypothesis_id, "status": h.status}


@app.post("/api/hypotheses/{hypothesis_id}/result")
def record_hypothesis_result(hypothesis_id: str, payload: dict) -> dict:
    """Record an evaluation. Requires method + metrics — 'it went up' rejected."""
    method = str(payload.get("method", "")).strip()
    metrics = payload.get("metrics")
    if not method or not isinstance(metrics, dict):
        raise HTTPException(
            400, "result requires 'method' and 'metrics' object "
                 "(e.g. method='event_study', metrics={n, mean_excess, ...})"
        )
    verdict = str(payload.get("verdict", "inconclusive"))
    if verdict not in {"validated", "rejected", "inconclusive"}:
        raise HTTPException(400, "verdict must be validated|rejected|inconclusive")
    with SessionLocal() as s:
        h = s.get(Hypothesis, hypothesis_id)
        if h is None:
            raise HTTPException(404, "hypothesis not found")
        h.status = "active" if verdict == "validated" else verdict
        # 'validated' needs stronger evidence than a single run — keep it
        # reviewable: result stores everything, status can be walked back.
        h.result = {
            "method": method, "metrics": metrics,
            "benchmark": payload.get("benchmark"),
            "notes": str(payload.get("notes", ""))[:4000],
            "evaluated_at": datetime.now(timezone.utc).isoformat(),
        }
        h.evaluated_at = datetime.now(timezone.utc).replace(tzinfo=None)
        s.commit()
        return {"ok": True, "status": h.status}


# ---------------------------------------------------------------------------
# /api/v1 aliases — spec §22 route parity (thin wrappers over /api logic)
# ---------------------------------------------------------------------------


@app.get("/api/v1/market/overview")
def v1_overview() -> dict:
    return overview()


@app.get("/api/v1/market/regime")
def v1_regime() -> list[dict]:
    return regime()


@app.get("/api/v1/securities")
def v1_securities(
    q: str = "", country: str | None = None,
    limit: int = Query(50, le=500),
) -> list[dict]:
    return securities(q=q, country=country, limit=limit)


@app.get("/api/v1/securities/{security_id}")
def v1_security(security_id: str) -> dict:
    return security_detail(security_id)


@app.get("/api/v1/securities/{security_id}/fundamentals")
def v1_fundamentals(security_id: str) -> dict:
    d = security_detail(security_id)
    return {"security_id": security_id,
            "latest": d.get("latest_fundamentals")}


@app.get("/api/v1/securities/{security_id}/news")
def v1_security_news(security_id: str, limit: int = Query(50, le=200)) -> list[dict]:
    return [e for e in security_detail(security_id)["events"]][:limit]


@app.get("/api/v1/securities/{security_id}/events")
def v1_security_events(security_id: str) -> list[dict]:
    return security_detail(security_id)["events"]


@app.get("/api/securities/{security_id}/factors")
def security_factors(security_id: str) -> dict:
    """Piotroski F-score + Greenblatt ROC/EY — live yfinance fetch (slow)."""
    with SessionLocal() as s:
        sec = s.get(Security, security_id)
        if sec is None:
            raise HTTPException(404, "security not found")
        yf_sym = sec.yf_symbol
    if not yf_sym:
        return {"error": "no yfinance symbol"}
    from apex.analysis import factors

    return {"security_id": security_id, "symbol": sec.symbol, **factors.fetch_factors_yf(yf_sym)}


@app.get("/api/v1/securities/{security_id}/predictions")
def v1_security_predictions(security_id: str) -> list[dict]:
    return security_detail(security_id)["predictions"]


@app.get("/api/v1/discovery/opportunities")
def v1_opportunities(
    country: str | None = None, state: str | None = None,
    limit: int = Query(50, le=200),
) -> list[dict]:
    return discovery_opportunities(country=country, state=state, limit=limit)


@app.get("/api/v1/discovery/growth-inflections")
def v1_growth(
    country: str = "IN", limit: int = Query(10, le=50),
) -> dict:
    return discovery_growth(country=country, limit=limit)


@app.get("/api/v1/discovery/unusual-activity")
def v1_unusual(
    country: str = "US", limit: int = Query(2000, le=10000),
) -> dict:
    return discovery_unusual(country=country, limit=limit)


@app.get("/api/v1/news/feed")
def v1_news(
    country: str | None = None, limit: int = Query(50, le=200),
) -> list[dict]:
    return news_feed(country=country, limit=limit)


@app.get("/api/v1/events/feed")
def v1_events(
    country: str | None = None, event_type: str | None = None,
    min_materiality: float = 0.0, limit: int = Query(50, le=200),
) -> list[dict]:
    return events(country=country, event_type=event_type,
                  min_materiality=min_materiality, limit=limit)


@app.get("/api/v1/predictions")
def v1_predictions(
    status: str | None = None, limit: int = Query(50, le=200),
) -> list[dict]:
    return predictions(status=status, limit=limit)


@app.get("/api/v1/predictions/history")
def v1_pred_history() -> dict:
    return prediction_metrics()


@app.get("/api/v1/system/health")
def v1_health() -> dict:
    return health()


@app.get("/api/v1/watchlists")
def v1_watchlists() -> list[dict]:
    return list_watchlists()


@app.get("/api/v1/governance/{security_id}")
def v1_governance(security_id: str) -> dict:
    return governance(security_id)


@app.get("/api/v1/relationships/{entity_id}")
def v1_relationships(entity_id: str) -> list[dict]:
    return relationships(entity_id)


@app.get("/api/v1/policies")
def v1_policies(security_id: str | None = None) -> list[dict]:
    return policies(security_id=security_id)


@app.get("/api/v1/signals")
def v1_signals(
    security_id: str | None = None, signal_type: str | None = None,
    limit: int = Query(100, le=1000),
) -> list[dict]:
    return list_signals(security_id=security_id, signal_type=signal_type, limit=limit)


# ---------------------------------------------------------------------------
# Research: experiments, knowledge base, valuation (spec Parts 9/12)
# ---------------------------------------------------------------------------


@app.get("/api/experiments")
def list_experiments(limit: int = Query(50, le=500)) -> list[dict]:
    from apex.research.experiments import list_experiments as _list

    return _list(limit)


@app.get("/api/kb")
def knowledge_base(concept: str | None = None) -> dict:
    from apex.research import resources

    items = resources.by_concept(concept) if concept else resources.RESOURCES
    return {"count": len(items), "resources": items}


@app.get("/api/securities/{security_id}/valuation")
def security_valuation(security_id: str, model: str = "all") -> dict:
    """Valuation/forensic models — live yfinance fetch (slow, ~seconds)."""
    import yfinance as yf

    from apex.analysis import fundamentals as fund_mod
    from apex.analysis import valuation as val

    with SessionLocal() as s:
        sec = s.get(Security, security_id)
        if sec is None:
            raise HTTPException(404, "security not found")
        yf_sym = sec.yf_symbol
    if not yf_sym:
        return {"error": "no yfinance symbol"}
    t = yf.Ticker(yf_sym)
    info = t.info or {}
    snap = fund_mod.extract_metrics(info)

    def cell(df, *names):
        if df is None or df.empty:
            return None
        idx = df.index.astype(str).str.lower()
        for n in names:
            hits = df.index[idx.str.contains(n.lower(), regex=False)]
            if len(hits):
                try:
                    v = float(df.loc[hits[0]].iloc[0])
                    return v if v == v else None
                except Exception:
                    return None
        return None

    out: dict[str, Any] = {"security_id": security_id, "symbol": sec.symbol}
    if model in {"all", "graham"}:
        out["graham_defensive"] = val.graham_defensive(snap)
    if model in {"all", "altman"}:
        bal = t.balance_sheet
        wc = None
        ca, cl = cell(bal, "Total Current Assets"), cell(bal, "Total Current Liabilities")
        if ca is not None and cl is not None:
            wc = ca - cl
        out["altman_z"] = val.altman_z(
            working_capital=wc, total_assets=cell(bal, "Total Assets"),
            retained_earnings=cell(bal, "Retained Earnings"),
            ebit=cell(t.financials, "Operating Income", "EBIT"),
            market_cap_equity=info.get("marketCap") or None,
            total_liabilities=cell(bal, "Total Liabilities Net Minority Interest",
                                   "Total Liabilities"),
            revenue=cell(t.financials, "Total Revenue", "Revenue"),
        )
    if model in {"all", "beneish"}:
        def shift(df):
            return df.iloc[:, 1:] if df is not None and df.shape[1] > 1 else df
        out["beneish_m"] = val.beneish_m(
            t.financials, shift(t.financials),
            t.balance_sheet, shift(t.balance_sheet),
            t.cashflow, shift(t.cashflow))
    if model in {"all", "dcf"}:
        net_debt = ((snap.get("total_debt") or 0) - (snap.get("total_cash") or 0))
        out["dcf_fcff"] = val.dcf_fcff(
            fcf_ttm=snap.get("fcf"), growth_5y=0.08, wacc=0.09,
            terminal_growth=0.025, net_debt=net_debt,
            shares_out=snap.get("shares_outstanding"))
    if model in {"all", "ddm"}:
        dps = info.get("trailingAnnualDividendRate")
        out["gordon_ddm"] = (val.gordon_ddm(dps, growth=0.05,
                                            required_return=0.09)
                             if dps else {"skipped": "no dividend data"})
    return out


@app.get("/api/v1/strategies")
def v1_strategies(family: str | None = None) -> dict:
    return list_strategies(family=family)


# ---------------------------------------------------------------------------
# Quantitative research endpoints (screens, risk, portfolio, factor research,
# company report, ML registry)
# ---------------------------------------------------------------------------


@app.get("/api/securities/{security_id}/screens")
def security_screens(security_id: str) -> dict:
    """Lynch/GARP/quality screens over the latest fundamentals snapshot."""
    from apex.analysis import fundamentals as fund_mod
    from apex.analysis import screens as scr

    with SessionLocal() as s:
        sec = s.get(Security, security_id)
        if sec is None:
            raise HTTPException(404, "security not found")
    snap = fund_mod.latest_snapshot(security_id) or {}
    metrics = {k: v for k, v in snap.items() if k != "flags"}
    if not metrics:
        return {"security_id": security_id, "symbol": sec.symbol,
                "error": "no fundamentals snapshot — run snapshot worker "
                         "or valuation endpoint for live data"}
    return {
        "security_id": security_id, "symbol": sec.symbol,
        "lynch": scr.lynch_classify(metrics),
        "garp": scr.garp_screen(metrics),
        "quality": scr.quality_score(metrics),
    }


@app.get("/api/securities/{security_id}/report")
def security_report(security_id: str, live: bool = False) -> dict:
    """17-section evidence-based company research report."""
    from apex.research import company_report

    out = company_report.build_report(security_id, include_live=live)
    if "error" in out:
        raise HTTPException(404, out["error"])
    return out


def _price_frame(country: str, symbol: str):
    from apex.analysis import prices as price_store
    df = price_store.load(country, symbol)
    if df.empty:
        df = price_store.fetch_yf(symbol, period="1y")
    return df


@app.get("/api/risk")
def risk_metrics(
    symbol: str,
    market: str = "US",
    benchmark: str | None = None,
) -> dict:
    """Beta/alpha, VaR/CVaR, performance over stored (or fetched) prices."""
    from apex.analysis import risk as risk_mod

    country = "IN" if market.lower() in {"india", "in"} else "US"
    sym = symbol.strip().upper()
    df = _price_frame(country, sym)
    if df.empty:
        raise HTTPException(404, f"no price data for {sym}")
    rets = risk_mod.daily_returns(df["close"].values)
    out = {"symbol": sym, "market": country, "n_bars": len(df),
           "performance": risk_mod.performance(rets),
           "var_cvar_95": risk_mod.var_cvar(rets, 0.95)}
    bench_sym = benchmark or ("SPY" if country == "US" else "^NSEI")
    bdf = _price_frame(country, bench_sym)
    if not bdf.empty:
        brets = risk_mod.daily_returns(bdf["close"].values)
        n = min(len(rets), len(brets))
        if n >= 10:
            out["beta_alpha"] = risk_mod.beta_alpha(rets[-n:], brets[-n:])
    return out


@app.get("/api/factor-research")
def factor_research(
    market: str = "US",
    limit: int = Query(30, le=200),
    horizon: int = 21,
) -> dict:
    """Cross-sectional factor ICs (momentum/low-vol/reversal) over stored prices."""
    import pandas as pd

    from apex.analysis import factor_research as fr
    from apex.analysis import prices as price_store

    country = "IN" if market.lower() in {"india", "in"} else "US"
    root = price_store.SETTINGS.price_dir / country
    if not root.exists():
        return {"error": "no price store", "market": country}
    syms = sorted(p.stem for p in root.glob("*.parquet"))[:limit]
    frames = {}
    for sym in syms:
        df = price_store.load(country, sym)
        if len(df) > 300:
            frames[sym] = df.set_index("date")["close"]
    if len(frames) < 10:
        return {"error": "need >=10 symbols with >300 bars",
                "have": len(frames), "market": country}
    px = pd.DataFrame(frames).sort_index()
    rets = px.pct_change()
    formation = [rets.index[-63], rets.index[-42], rets.index[-21]]
    panels: dict[str, list] = {}
    for fd in formation:
        pos = rets.index.get_loc(fd)
        win = rets.iloc[pos - 63: pos + 1]
        panels.setdefault("momentum", []).append(
            (1 + win.iloc[:-21]).prod() - 1)
        panels.setdefault("low_vol", []).append(-win.std())
        panels.setdefault("reversal", []).append(
            -((1 + win.iloc[-21:]).prod() - 1))
    factor_by_date = {k: pd.DataFrame(v, index=formation)
                      for k, v in panels.items()}
    out = fr.ic_series(rets, factor_by_date, horizon=horizon, step=21)
    out["market"] = country
    out["n_symbols"] = len(frames)
    return out


@app.get("/api/portfolio/compare")
def portfolio_compare(
    market: str = "US",
    symbols: str = "",
    limit: int = Query(20, le=100),
) -> dict:
    """Weighting-scheme comparison over stored prices."""
    import pandas as pd

    from apex.analysis import portfolio as pf
    from apex.analysis import prices as price_store

    country = "IN" if market.lower() in {"india", "in"} else "US"
    if symbols:
        syms = [s.strip().upper() for s in symbols.split(",") if s.strip()]
    else:
        root = price_store.SETTINGS.price_dir / country
        syms = sorted(p.stem for p in root.glob("*.parquet"))[:limit] \
            if root.exists() else []
    frames = {}
    for sym in syms:
        df = price_store.load(country, sym)
        if not df.empty:
            frames[sym] = df.set_index("date")["close"]
    if len(frames) < 2:
        raise HTTPException(404, "need >=2 symbols with price data")
    px = pd.DataFrame(frames).sort_index()
    rets = px.pct_change().dropna(how="all")
    return {"market": country, **pf.compare_weightings(list(frames), rets)}


@app.get("/api/ml/models")
def ml_models() -> dict:
    """ML capability map + evaluation registry (model cards)."""
    from apex.ml import evaluate as ml

    return {"capabilities": ml.available_estimators(),
            "registry": ml.list_registry(limit=50)}


@app.get("/api/forensics")
def forensics(symbol: str, market: str = "US") -> dict:
    """Forensic accounting ratios for a ticker (yfinance statements)."""
    import yfinance as yf

    from apex.analysis import forensics as fore
    from apex.analysis import fundamentals as fund_mod

    country = "IN" if market.lower() in {"india", "in"} else "US"
    yf_sym = _yf_ticker(symbol, country)
    t = yf.Ticker(yf_sym)
    info = t.info or {}
    snap = fund_mod.extract_metrics(info) if info else {}
    out = fore.forensic_report(t.income_stmt, t.balance_sheet,
                               t.cashflow, ebitda=snap.get("ebitda"))
    out["symbol"] = yf_sym
    return out


@app.get("/api/pairs")
def pairs_diagnostics(
    symbol_a: str, symbol_b: str, market: str = "US",
    period: str = "2y", window: int = Query(60, ge=20, le=250),
    backtest: bool = False, entry_z: float = 2.0, exit_z: float = 0.5,
) -> dict:
    """Pairs diagnostics: hedge ratio, spread z, half-life. With
    ``backtest=true`` also runs the two-leg z-score engine."""
    import yfinance as yf

    from apex.analysis import pairs as pair_mod

    country = "IN" if market.lower() in {"india", "in"} else "US"
    ca = yf.Ticker(_yf_ticker(symbol_a, country)).history(
        period=period)["Close"]
    cb = yf.Ticker(_yf_ticker(symbol_b, country)).history(
        period=period)["Close"]
    if ca.empty or cb.empty:
        raise HTTPException(404, "no price data for one or both symbols")
    out = pair_mod.pairs_diagnostics(ca, cb, window=window)
    out["symbols"] = [symbol_a.upper(), symbol_b.upper()]
    out["market"] = country
    if backtest:
        out["backtest"] = pair_mod.pairs_backtest(
            ca, cb, entry_z=entry_z, exit_z=exit_z)
    return out


@app.get("/api/sizing")
def sizing_compare(
    market: str = "US",
    symbols: str = "",
    equity: float = Query(100_000.0, gt=0),
    top: int = Query(10, ge=1, le=100),
    limit: int = Query(10, le=50),
) -> dict:
    """Compare position-sizing rules (equal_slot, fixed_risk, atr_risk,
    inverse_vol, reinvested_equal_slot, fixed_fraction) over stored OHLCV."""
    from apex.analysis import prices as price_store
    from apex.analysis import sizing as sz

    country = "IN" if market.lower() in {"india", "in"} else "US"
    if symbols:
        syms = [s.strip().upper() for s in symbols.split(",") if s.strip()]
    else:
        root = price_store.SETTINGS.price_dir / country
        syms = sorted(p.stem for p in root.glob("*.parquet"))[:limit] \
            if root.exists() else []
    bars = {}
    for sym in syms:
        df = price_store.load(country, sym)
        if len(df) >= 60:
            bars[sym] = df
    if not bars:
        raise HTTPException(404, "no symbols with >=60 bars of price data")
    return sz.compare_sizing(bars, equity=equity, top=top)


@app.get("/api/pit-panel")
def pit_panel_endpoint(
    as_of: str = "", country: str = "", coverage: bool = False,
) -> dict:
    """Point-in-time fundamentals panel from snapshot history."""
    from datetime import date as _date

    from apex.analysis import pit_panel as pp

    with SessionLocal() as s:
        if coverage:
            return pp.coverage_report(s, country=country or None)
        d = _date.fromisoformat(as_of) if as_of else _date.today()
        panel = pp.panel_asof(s, d, country=country or None)
        return {"as_of": d.isoformat(), "n_symbols": len(panel),
                "symbols": sorted(panel),
                "sample": {k: panel[k] for k in sorted(panel)[:10]},
                "coverage": pp.coverage_report(s, country=country or None)}


@app.get("/api/search")
def kb_search(q: str, limit: int = Query(8, ge=1, le=50)) -> dict:
    """Keyword search across methodology resources + documents + news."""
    from apex.research import search as search_mod

    return search_mod.search(q, limit=limit)


@app.get("/api/stress")
def stress_test(
    symbols: str,
    market: str = "US",
    period: str = "2y",
    horizon: int = Query(126, ge=21, le=756),
    sims: int = Query(2000, ge=100, le=20000),
) -> dict:
    """Equal-weight portfolio stress: historical worst windows +
    block-bootstrap Monte Carlo."""
    import pandas as pd
    import yfinance as yf

    from apex.analysis import stress as stress_mod

    country = "IN" if market.lower() in {"india", "in"} else "US"
    syms = [s.strip().upper() for s in symbols.split(",") if s.strip()]
    closes = {}
    for sym in syms:
        df = yf.Ticker(_yf_ticker(sym, country)).history(period=period)
        if not df.empty:
            closes[sym] = df["Close"]
    if not closes:
        raise HTTPException(404, "no price data")
    px = pd.DataFrame(closes).sort_index()
    rets = px.pct_change()
    weights = {s: 1.0 / len(closes) for s in px.columns}
    port = rets[list(px.columns)].mul(
        pd.Series(weights)).sum(axis=1).dropna().values
    return {
        "historical_stress": stress_mod.historical_stress(
            rets, weights, window=20, n_scenarios=5),
        "monte_carlo": stress_mod.monte_carlo(
            port, horizon_days=horizon, n_sims=sims),
        "symbols": syms, "weights": weights, "market": country,
    }


@app.get("/api/validate")
def validate_returns(
    symbol: str, market: str = "US", period: str = "5y",
    trials: int = Query(1, ge=1, le=10000),
) -> dict:
    """Deflated Sharpe + bootstrap CIs on a ticker's return stream."""
    import yfinance as yf

    from apex.analysis import validation as val

    country = "IN" if market.lower() in {"india", "in"} else "US"
    yf_sym = _yf_ticker(symbol, country)
    df = yf.Ticker(yf_sym).history(period=period)
    if df.empty or len(df) < 60:
        raise HTTPException(404, "insufficient price history")
    rets = df["Close"].pct_change().dropna().values
    return {
        "symbol": yf_sym, "market": country, "n_obs": int(len(rets)),
        "deflated_sharpe": val.deflated_sharpe(rets, n_trials=trials),
        "bootstrap_mean": val.bootstrap_ci(rets, stat="mean", n_boot=1000),
        "bootstrap_sharpe": val.bootstrap_ci(rets, stat="sharpe",
                                             n_boot=1000),
    }


@app.get("/api/options/chain")
def options_chain(
    symbol: str, market: str = "US",
    expiry: str | None = None, strikes: int = Query(10, ge=1, le=50),
) -> dict:
    """Options chain analytics: PCR, max pain, IV + BSM greeks.

    US tickers via yfinance. India F&O chains are a documented gap —
    yfinance does not serve NSE/BSE option chains reliably.
    """
    import yfinance as yf

    from apex.analysis import options as opt_mod

    if market.lower() in {"india", "in"}:
        return {"error": "India F&O chains unsupported — yfinance does "
                         "not serve NSE/BSE option chains; use NSE "
                         "bhavcopy/option-chain archive instead",
                "market": "IN"}
    sym = symbol.strip().upper()
    t = yf.Ticker(sym)
    expiries = t.options
    if not expiries:
        raise HTTPException(404, f"no options for {sym}")
    exp = expiry or expiries[0]
    if exp not in expiries:
        raise HTTPException(400, f"expiry {exp} not available; "
                                 f"choices: {list(expiries)[:8]}")
    chain = t.option_chain(exp)
    spot = float(t.history(period="5d")["Close"].iloc[-1])
    out = {
        "symbol": sym, "expiry": exp, "spot": spot,
        "summary": opt_mod.chain_summary(chain.calls, chain.puts, spot),
        "greeks_iv": opt_mod.chain_greeks_and_iv(
            chain.calls, chain.puts, spot, exp, strikes=strikes),
        "all_expiries": list(expiries),
    }
    return out


@app.get("/api/data-quality")
def data_quality(market: str = "US", limit: int = Query(100, le=500)) -> dict:
    """Freshness + completeness report over the stored price universe."""
    import pandas as pd

    from apex.analysis import data_quality as dq_mod
    from apex.analysis import prices as price_store

    country = "IN" if market.lower() in {"india", "in"} else "US"
    root = price_store.SETTINGS.price_dir / country
    frames = {}
    if root.exists():
        for p in sorted(root.glob("*.parquet"))[:limit]:
            df = price_store.load(country, p.stem)
            if not df.empty:
                frames[p.stem] = df
    freshness = dq_mod.freshness_report(frames)
    # sample-level quality on up to 10 symbols (full scan is expensive)
    sample_scores = {}
    for sym in list(frames)[:10]:
        sample_scores[sym] = dq_mod.assess_price_frame(frames[sym])
    return {
        "market": country, "n_symbols": len(frames),
        "freshness": freshness, "sample_quality": sample_scores,
    }


@app.get("/api/v1/securities/{security_id}/report")
def v1_security_report(security_id: str, live: bool = False) -> dict:
    return security_report(security_id, live=live)


@app.get("/api/v1/securities/{security_id}/screens")
def v1_security_screens(security_id: str) -> dict:
    return security_screens(security_id)


@app.get("/api/v1/research/factor-ics")
def v1_factor_ics(
    market: str = "US", limit: int = Query(30, le=200),
    horizon: int = 21,
) -> dict:
    return factor_research(market=market, limit=limit, horizon=horizon)


@app.get("/api/v1/risk")
def v1_risk(
    symbol: str, market: str = "US", benchmark: str | None = None,
) -> dict:
    return risk_metrics(symbol=symbol, market=market, benchmark=benchmark)


@app.get("/api/v1/ml/models")
def v1_ml_models() -> dict:
    return ml_models()


_DASHBOARD_HTML = Path(__file__).with_name("market_dashboard.html").read_text(encoding="utf-8")


@app.get("/", response_class=HTMLResponse)
def dashboard() -> str:
    return _DASHBOARD_HTML
