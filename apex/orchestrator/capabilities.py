"""Executable capabilities — the orchestrator's tool belt.

Distinct from ``core.contracts`` manifests (declarative metadata): a
``Capability`` here is *runnable* — ``run(inputs) -> CapabilityResult``.
Every result carries output + evidence + limitations + metrics so the
investigation trail is auditable end to end.

Register with ``register_capability``; the orchestrator discovers
capabilities by id — adding a new one never changes orchestrator code.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class CapabilityResult:
    capability_id: str
    ok: bool
    output: dict[str, Any] = field(default_factory=dict)
    evidence: list[dict[str, Any]] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    elapsed_s: float = 0.0


@dataclass
class Capability:
    capability_id: str
    name: str
    category: str                     # acquisition|retrieval|ai|quant|
                                      # research|risk
    description: str = ""
    markets: tuple[str, ...] = ("IN", "US")
    fn: Callable[[dict[str, Any]], CapabilityResult] | None = None

    def run(self, inputs: dict[str, Any]) -> CapabilityResult:
        t0 = time.time()
        try:
            res = self.fn(inputs) if self.fn else CapabilityResult(
                capability_id=self.capability_id, ok=False,
                error="no implementation")
        except Exception as exc:  # noqa: BLE001 — capability isolation
            res = CapabilityResult(capability_id=self.capability_id,
                                   ok=False, error=str(exc)[:300])
        res.elapsed_s = round(time.time() - t0, 3)
        return res


_REGISTRY: dict[str, Capability] = {}


def register_capability(cap: Capability) -> Capability:
    if cap.capability_id in _REGISTRY:
        raise ValueError(f"duplicate capability {cap.capability_id!r}")
    _REGISTRY[cap.capability_id] = cap
    return cap


def get_capability(capability_id: str) -> Capability | None:
    return _REGISTRY.get(capability_id)


def list_capabilities(category: str | None = None) -> list[Capability]:
    out = list(_REGISTRY.values())
    if category:
        out = [c for c in out if c.category == category]
    return sorted(out, key=lambda c: c.capability_id)


# ---------------------------------------------------------------------------
# Built-in capabilities — thin, honest wrappers over existing modules.
# Each returns real data or an honest error; nothing is synthesized.
# ---------------------------------------------------------------------------


def _resolve_entity(inputs: dict) -> CapabilityResult:
    from apex.intelligence.entities import resolve_symbol, resolve_name
    cid = "entity.resolve"
    sym, name, mkt = (inputs.get("symbol"), inputs.get("name"),
                      (inputs.get("market") or "IN").upper())
    if not sym and not name:
        return CapabilityResult(cid, False, error="symbol or name required")
    m = resolve_symbol(sym, mkt) if sym else None
    via = "symbol"
    if m is None and name:
        m = resolve_name(name, mkt)
        via = "name"
    if m is None and sym:
        # bare NSE symbol -> try suffixed forms
        for cand in (f"{sym}.NS", f"{sym}.BO"):
            m = resolve_symbol(cand, mkt)
            if m is not None:
                via = f"symbol+{cand.split('.')[-1]}"
                break
    if m is None:
        return CapabilityResult(
            cid, True, output={"resolved": False, "query": sym or name},
            limitations=["no matching security in universe"])
    return CapabilityResult(
        cid, True,
        output={"resolved": True, "security_id": m.security_id,
                "symbol": m.symbol, "exchange": m.exchange,
                "confidence": m.confidence, "via": via},
        evidence=[{"kind": "security_master", "via": via}],
        metrics={"confidence": m.confidence})


def _recent_events(inputs: dict) -> CapabilityResult:
    from datetime import datetime, timedelta
    from sqlalchemy import select
    from apex.db import SessionLocal
    from apex.models import Event, EventSecurity, Security
    cid = "events.recent"
    sym = (inputs.get("symbol") or "").upper()
    hours = int(inputs.get("hours", 72))
    mkt = (inputs.get("market") or "IN").upper()
    since = datetime.utcnow() - timedelta(hours=hours)
    with SessionLocal() as s:
        q = select(Event).where(
            (Event.published_at >= since) |
            (Event.event_date >= since)).order_by(
            Event.published_at.desc().nullslast()).limit(200)
        if mkt:
            q = q.where(Event.country == mkt)
        rows = s.execute(q).scalars().all()
        out = []
        for ev in rows:
            secs = [sec.symbol for es in
                    s.query(EventSecurity).filter_by(
                        event_id=ev.event_id).all()
                    for sec in [s.get(Security, es.security_id)] if sec]
            if sym and sym not in {x.split(".")[0] for x in secs} \
                    and sym not in ev.headline.upper():
                continue
            out.append({"event_id": ev.event_id,
                        "type": ev.event_type.value,
                        "headline": ev.headline[:200],
                        "materiality": ev.materiality,
                        "direction": ev.direction,
                        "verification": ev.verification.value,
                        "published_at": str(ev.published_at
                                             or ev.event_date),
                        "securities": secs[:5]})
    return CapabilityResult(
        cid, True, output={"events": out[:30], "n": len(out)},
        evidence=[{"kind": "event_store", "n": len(out)}],
        limitations=["events reflect stored disclosures only"])


def _ownership(inputs: dict) -> CapabilityResult:
    import os
    from apex.intelligence.ownership import (
        latest_ownership,
        record_shareholding,
        record_shareholding_detail,
    )
    cid = "ownership.latest"
    sym = (inputs.get("symbol") or "").upper()
    mkt = (inputs.get("market") or "IN").upper()
    if not sym:
        return CapabilityResult(cid, False, error="symbol required")
    base = sym.split(".")[0]
    data = latest_ownership(base, market=mkt)
    if data is None and mkt == "IN" and not os.environ.get("PYTEST_CURRENT_TEST"):
        try:
            record_shareholding(base, market=mkt)
            record_shareholding_detail(base, market=mkt)
            data = latest_ownership(base, market=mkt)
        except Exception:  # noqa: BLE001
            pass
    if data is None:
        return CapabilityResult(
            cid, True, output={"symbol": base, "snapshot": None},
            limitations=["no shareholding snapshots stored yet — "
                         "worker coverage is rotating"])
    return CapabilityResult(
        cid, True, output={"symbol": base, "snapshot": data},
        evidence=[{"kind": "ownership_snapshot",
                   "pattern_date": data["pattern_date"],
                   "source": data["source"]}],
        limitations=[data.get("as_of_note", "")])


def _intel_summary(inputs: dict) -> CapabilityResult:
    from apex.intelligence.briefing_intel import intelligence_summary
    cid = "intel.summary"
    sym = inputs.get("symbol")
    out = intelligence_summary(
        hours=int(inputs.get("hours", 48)),
        market=(inputs.get("market") or "IN").upper(),
        symbols=[sym.split(".")[0]] if sym else None)
    return CapabilityResult(
        cid, True,
        output={"n_events": out.get("n_events"),
                "n_verified": out.get("n_verified"),
                "groups": {g: len(v) for g, v in
                           (out.get("groups") or {}).items()},
                "touched": out.get("touched_symbols", [])[:10]},
        evidence=[{"kind": "intelligence_summary"}],
        limitations=[out.get("unverified_note", "")])


def _price_stats(inputs: dict) -> CapabilityResult:
    import os
    from datetime import date
    import pandas as pd
    from apex.analysis import prices as price_store
    cid = "prices.summary"
    sym = (inputs.get("symbol") or "").upper()
    mkt = (inputs.get("market") or "IN").upper()
    if not sym:
        return CapabilityResult(cid, False, error="symbol required")
    # price store is keyed by yfinance symbol (RELIANCE.NS) — resolve
    # via the security master before falling back to bare forms
    candidates = [sym]
    try:
        from sqlalchemy import select
        from apex.db import SessionLocal
        from apex.models import Security
        with SessionLocal() as s:
            sec = s.execute(select(Security).where(
                Security.country == mkt,
                Security.symbol == sym.split(".")[0])).scalars().first()
            if sec is not None and sec.yf_symbol != sym:
                candidates.insert(0, sec.yf_symbol)
    except Exception:  # noqa: BLE001
        pass
    for cand in (sym, sym.split(".")[0], f"{sym.split('.')[0]}.NS",
                 f"{sym.split('.')[0]}.BO"):
        if cand not in candidates:
            candidates.append(cand)
    df = pd.DataFrame()
    used_cand = candidates[0]
    for cand in candidates:
        df = price_store.load(mkt, cand)
        if df is not None and not df.empty:
            used_cand = cand
            break
    live = None
    if not os.environ.get("PYTEST_CURRENT_TEST"):
        stale = df.empty or (
            date.today() - pd.to_datetime(df["date"].iloc[-1]).date()
        ).days >= 1
        if stale:
            fresh = price_store.ensure_fresh(mkt, used_cand, min_bars=250, max_stale_days=1)
            if not fresh.empty:
                df = fresh
        live = price_store.live_quote(used_cand)
    if df is None or df.empty:
        return CapabilityResult(
            cid, True, output={"symbol": sym, "bars": 0},
            limitations=["no stored price history"])
    import numpy as np
    close = df["close"].astype(float)
    vol = df["volume"].astype(float) if "volume" in df else None
    rets = close.pct_change().dropna()
    out = {
        "symbol": sym, "bars": int(len(df)),
        "first": str(df["date"].iloc[0])[:10],
        "last": str(df["date"].iloc[-1])[:10],
        "last_close": float(close.iloc[-1]),
        "ret_20d": float(close.iloc[-1] / close.iloc[-21] - 1)
        if len(close) > 21 else None,
        "ret_60d": float(close.iloc[-1] / close.iloc[-61] - 1)
        if len(close) > 61 else None,
        "vol_20d": float(rets.tail(20).std() * np.sqrt(252))
        if len(rets) >= 20 else None,
        "max_drawdown": float(
            (close / close.cummax() - 1).min()) if len(close) else None,
    }
    if vol is not None:
        out["dollar_vol_20d"] = float(
            (close * vol).tail(20).median())
    if live is not None:
        out["live_quote"] = live
    return CapabilityResult(
        cid, True, output=out,
        evidence=[{"kind": "price_store", "bars": int(len(df))}],
        limitations=["daily bars; no intraday"])


def _fundamentals(inputs: dict) -> CapabilityResult:
    import os
    from sqlalchemy import select
    from apex.db import SessionLocal
    from apex.models import FundamentalSnapshot, Security
    cid = "fundamentals.snapshot"
    sym = (inputs.get("symbol") or "").upper()
    mkt = (inputs.get("market") or "IN").upper()
    if not sym:
        return CapabilityResult(cid, False, error="symbol required")
    base = sym.split(".")[0]
    with SessionLocal() as s:
        sec = s.execute(select(Security).where(
            Security.country == mkt,
            Security.symbol == base)).scalars().first()
        if sec is None:
            sec = s.execute(select(Security).where(
                Security.symbol.like(f"{base}%"))).scalars().first()
        if sec is None:
            return CapabilityResult(
                cid, True, output={"symbol": sym, "snapshot": None},
                limitations=["security not found or no fundamentals"])
        snap = s.execute(select(FundamentalSnapshot).where(
            FundamentalSnapshot.security_id == sec.security_id)
            .order_by(FundamentalSnapshot.period_end.desc(),
                      FundamentalSnapshot.filed_at.desc().nullslast())
            .limit(1)).scalar_one_or_none()
        if snap is None and not os.environ.get("PYTEST_CURRENT_TEST"):
            try:
                from apex.analysis import fundamentals as fund_mod
                fund_mod.snapshot_security(sec)
                snap = s.execute(select(FundamentalSnapshot).where(
                    FundamentalSnapshot.security_id == sec.security_id)
                    .order_by(FundamentalSnapshot.period_end.desc(),
                              FundamentalSnapshot.filed_at.desc().nullslast())
                    .limit(1)).scalar_one_or_none()
            except Exception:  # noqa: BLE001
                pass
    if snap is None:
        return CapabilityResult(
            cid, True, output={"symbol": sec.symbol, "snapshot": None},
            limitations=["no fundamental snapshot — US XBRL only today"])
    return CapabilityResult(
        cid, True,
        output={"symbol": sec.symbol,
                "snapshot": {"period_end": str(snap.period_end),
                             "filed_at": str(snap.filed_at)
                             if snap.filed_at else None,
                             "metric_set": snap.metric_set,
                             "metrics": snap.metrics}},
        evidence=[{"kind": "fundamental_snapshot",
                   "period_end": str(snap.period_end),
                   "filed_at": str(snap.filed_at)
                   if snap.filed_at else None,
                   "source": snap.source}],
        limitations=["US XBRL coverage; IN absent"])


def _insider_activity(inputs: dict) -> CapabilityResult:
    from apex.intelligence.insider import (insider_history,
                                           insider_summary,
                                           pledge_history)
    cid = "insider.activity"
    sym = (inputs.get("symbol") or "").upper().split(".")[0]
    mkt = (inputs.get("market") or "IN").upper()
    days = int(inputs.get("days", 180))
    if not sym:
        return CapabilityResult(cid, False, error="symbol required")
    events = insider_history(sym, days=days, market=mkt)
    pledges = pledge_history(sym, market=mkt)
    buys = sum(1 for e in events if e.get("direction") == "positive")
    sells = sum(1 for e in events if e.get("direction") == "negative")
    return CapabilityResult(
        cid, True,
        output={"symbol": sym, "days": days, "n_events": len(events),
                "n_buy_side": buys, "n_sell_side": sells,
                "events": events[:15], "pledges": pledges[:4]},
        evidence=[{"kind": "insider_events", "n": len(events)},
                  {"kind": "pledge_snapshots", "n": len(pledges)}],
        limitations=[
            "PIT Reg-7 XBRL coverage starts ~May 2026 — earlier "
            "disclosures may be absent",
            "pledge pct_of_promoter is a derived ratio",
            "disclosed transactions are not conviction signals"])


def _news_recent(inputs: dict) -> CapabilityResult:
    from datetime import datetime, timedelta
    from sqlalchemy import or_, select
    from apex.db import SessionLocal
    from apex.models import NewsItem
    cid = "news.recent"
    sym = (inputs.get("symbol") or "").upper().split(".")[0]
    mkt = (inputs.get("market") or "IN").upper()
    days = int(inputs.get("days", 14))
    if not sym:
        return CapabilityResult(cid, False, error="symbol required")
    since = datetime.utcnow() - timedelta(days=days)
    with SessionLocal() as s:
        rows = s.execute(select(NewsItem).where(
            NewsItem.retrieved_at >= since,
            or_(NewsItem.title.ilike(f"%{sym}%"),
                NewsItem.content.ilike(f"%{sym}%")))
            .order_by(NewsItem.published_at.desc().nullslast())
            .limit(40)).scalars().all()
    out = [{"title": n.title[:200], "publisher": n.publisher,
            "feed": n.feed, "tier": n.source_tier.value,
            "published_at": str(n.published_at),
            "url": n.url[:200]} for n in rows[:25]]
    return CapabilityResult(
        cid, True, output={"symbol": sym, "days": days,
                           "items": out, "n": len(out)},
        evidence=[{"kind": "news_items", "n": len(out)}],
        limitations=["symbol matched on title/content text — "
                     "no entity link guarantee"])


def _events_measured(inputs: dict) -> CapabilityResult:
    from apex.intelligence.event_stats import (latest_stats,
                                               symbol_event_context)
    cid = "events.measured"
    sym = (inputs.get("symbol") or "").upper().split(".")[0]
    mkt = (inputs.get("market") or "IN").upper()
    if not sym:
        return CapabilityResult(cid, False, error="symbol required")
    ctx = symbol_event_context(mkt, sym, recent_days=30)
    market_stats = latest_stats(mkt)
    usable = {r["event_type"]: r for r in market_stats["stats"]
              if r["usable"]}
    return CapabilityResult(
        cid, True,
        output={"symbol": sym, "n_recent": ctx["n_recent"],
                "recent_by_type": {
                    t: {"n": len(v)} for t, v in
                    ctx["recent"].items()},
                "measured_for_symbol": ctx["measured"],
                "market_usable_types": sorted(usable),
                "n_usable_types": market_stats["n_usable"]},
        evidence=[{"kind": "event_type_stats",
                   "n_types": market_stats["n_types"]}],
        limitations=[
            "type-level stats are cross-sectional averages, not "
            "symbol-specific predictions",
            "usable=false rows are insufficient-sample — do not cite "
            "as evidence",
            "cross-sectional dependence not corrected; t-stats "
            "descriptive only"])


def _verdict(inputs: dict) -> CapabilityResult:
    from apex.research.verdict import assess_security
    cid = "verdict.assess"
    sym = (inputs.get("symbol") or "").upper().split(".")[0]
    mkt = (inputs.get("market") or "IN").upper()
    if not sym:
        return CapabilityResult(cid, False, error="symbol required")
    horizon = inputs.get("horizon") or "swing"
    out = assess_security(sym, mkt, horizon=horizon, persist=False)
    return CapabilityResult(
        cid, True,
        output={"symbol": out["symbol"], "verdict": out["verdict"],
                "confidence": out["confidence"],
                "horizon": out["horizon_label"],
                "domain_directions": {k: v["direction"] for k, v in
                                      out["domain_assessments"].items()},
                "conflicts": out["conflicts"],
                "reasons": out["reasons"][:8],
                "missing_info": out["missing_info"][:8]},
        evidence=[{"kind": "investment_verdict",
                   "verdict": out["verdict"],
                   "confidence": out["confidence"]}],
        limitations=[
            "research classification, not a trading instruction",
            "verdict depends on which evidence domains have data — "
            "check missing_info before citing",
            "INSUFFICIENT_EVIDENCE/NO_RECOMMENDATION are valid "
            "outputs, not failures"])


def _regime(inputs: dict) -> CapabilityResult:
    from sqlalchemy import select
    from apex.db import SessionLocal
    from apex.models import RegimeHistory
    cid = "market.regime"
    mkt = (inputs.get("market") or "IN").upper()
    with SessionLocal() as s:
        rows = s.execute(select(RegimeHistory).where(
            RegimeHistory.market == mkt).order_by(
            RegimeHistory.as_of.desc()).limit(5)).scalars().all()
    return CapabilityResult(
        cid, True,
        output={"regimes": [{"as_of": str(r.as_of),
                             "regime": r.regime.value
                             if hasattr(r.regime, "value") else r.regime,
                             "confidence": r.confidence}
                            for r in rows]},
        evidence=[{"kind": "regime_history", "n": len(rows)}],
        limitations=["regime is model-estimated, not observed"])


def _seed_registry() -> None:
    for cap in (
        Capability("entity.resolve", "Entity resolution", "retrieval",
                   "symbol/name -> canonical Security", fn=_resolve_entity),
        Capability("events.recent", "Recent events", "retrieval",
                   "stored events by symbol/market/window",
                   fn=_recent_events),
        Capability("ownership.latest", "Ownership snapshot", "retrieval",
                   "latest quarterly shareholding + QoQ deltas",
                   fn=_ownership),
        Capability("insider.activity", "Insider & pledge activity",
                   "retrieval",
                   "PIT Reg-7 insider trades + promoter pledge levels",
                   fn=_insider_activity),
        Capability("news.recent", "Recent news mentions", "retrieval",
                   "news_items mentioning the symbol", fn=_news_recent),
        Capability("events.measured", "Measured event effects",
                   "quant",
                   "post-event abnormal returns per event type "
                   "(event_type_stats)", fn=_events_measured),
        Capability("intel.summary", "Intelligence digest", "retrieval",
                   "grouped recent verified events", fn=_intel_summary),
        Capability("prices.summary", "Price statistics", "quant",
                   "returns/vol/drawdown/liquidity from stored bars",
                   fn=_price_stats),
        Capability("fundamentals.snapshot", "Fundamentals", "quant",
                   "latest fundamental snapshot (US XBRL only)",
                   fn=_fundamentals),
        Capability("market.regime", "Market regime", "quant",
                   "latest regime estimates", fn=_regime),
        Capability("verdict.assess", "Collective investment verdict",
                   "synthesis",
                   "multi-domain evidence -> research verdict "
                   "(STRONG_BUY…NO_RECOMMENDATION)", fn=_verdict),
    ):
        register_capability(cap)


_seed_registry()
