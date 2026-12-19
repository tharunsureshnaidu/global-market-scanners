"""Temporal Financial Knowledge Graph powered by NetworkX.

Constructs an evidence-backed multi-relational graph over live APEX tables:
- Securities (nodes with market, exchange, sector, industry)
- Cross-market transmission channels (``Relationship`` rows: commodity, FX, theme -> sector/security)
- Sector peers (derived from populated ``Security.sector``)
- Government contract dependencies (``GovernmentContract`` -> ``gov:{country}``)
- Promoter / institutional links and recent material ``Event`` exposures

Every edge carries ``rel_type``, ``confidence``, ``source``, and ``effective_date``.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import networkx as nx
from sqlalchemy import desc, select

from apex.db import SessionLocal
from apex.models import (
    Event,
    EventSecurity,
    GovernmentContract,
    ListingStatus,
    Relationship,
    Security,
)


def build_knowledge_graph(*, max_events: int = 200) -> nx.MultiDiGraph:
    """Build an in-memory temporal financial knowledge graph from DB."""
    g = nx.MultiDiGraph()
    cutoff = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=30)

    with SessionLocal() as s:
        secs = s.execute(
            select(Security).where(Security.status == ListingStatus.ACTIVE)
        ).scalars().all()
        sec_by_id: dict[str, Security] = {}
        sec_by_sector: dict[str, list[Security]] = {}

        for sec in secs:
            sec_by_id[sec.security_id] = sec
            if sec.sector:
                sec_by_sector.setdefault(f"{sec.country}:{sec.sector}", []).append(sec)

        # 1. Cross-market / supply-chain relationships
        rels = s.execute(select(Relationship)).scalars().all()
        for r in rels:
            ev = r.evidence if isinstance(r.evidence, dict) else {}
            if r.from_security_id and r.from_security_id in sec_by_id:
                fsec = sec_by_id[r.from_security_id]
                src_node = f"company:{fsec.country}:{fsec.symbol}"
                g.add_node(src_node, kind="company", market=fsec.country, symbol=fsec.symbol, label=fsec.name or fsec.symbol)
            else:
                src_key = str(ev.get("source") or ev.get("channel") or r.from_issuer_id or r.rel_type)
                src_node = f"driver:{src_key}"
                g.add_node(src_node, kind="driver", label=src_key)

            if r.to_security_id and r.to_security_id in sec_by_id:
                tsec = sec_by_id[r.to_security_id]
                tgt_node = f"company:{tsec.country}:{tsec.symbol}"
                g.add_node(tgt_node, kind="company", market=tsec.country, symbol=tsec.symbol, label=tsec.name or tsec.symbol)
            else:
                tgt_key = str(ev.get("target_sector") or r.to_issuer_id or r.rel_type)
                tgt_node = f"sector:IN:{tgt_key}"
                g.add_node(tgt_node, kind="sector", label=tgt_key)

            g.add_edge(
                src_node,
                tgt_node,
                rel_type=r.rel_type,
                confidence=round(float(r.confidence or 0.5), 3),
                source=r.source or "cross_market",
                effective_date=str(r.valid_from or r.created_at)[:10],
                evidence={"mechanism": r.mechanism, "direction": r.direction, **ev},
            )

        # 2. Sector membership edges (bounded to securities with sectors)
        for sec_key, peers in sec_by_sector.items():
            mkt, sector_name = sec_key.split(":", 1)
            sector_node = f"sector:{mkt}:{sector_name}"
            g.add_node(sector_node, kind="sector", market=mkt, label=sector_name)
            for sec in peers[:80]:
                c_node = f"company:{sec.country}:{sec.symbol}"
                g.add_node(
                    c_node, kind="company", market=sec.country,
                    symbol=sec.symbol, label=sec.name or sec.symbol,
                    sector=sec.sector, industry=sec.industry,
                )
                g.add_edge(
                    c_node, sector_node,
                    rel_type="belongs_to_sector",
                    confidence=0.95,
                    source="security_master",
                    effective_date=str(sec.updated_at or sec.created_at)[:10],
                )

        # 3. Government contract dependencies
        tenders = s.execute(
            select(GovernmentContract)
            .where(GovernmentContract.security_id.isnot(None))
            .order_by(desc(GovernmentContract.awarded_on))
            .limit(100)
        ).scalars().all()
        for t in tenders:
            sec = sec_by_id.get(t.security_id)
            if sec is None:
                continue
            c_node = f"company:{sec.country}:{sec.symbol}"
            gov_node = f"gov:{sec.country}"
            g.add_node(c_node, kind="company", market=sec.country, symbol=sec.symbol, label=sec.name or sec.symbol)
            g.add_node(gov_node, kind="government", market=sec.country, label=f"{sec.country} Government")
            g.add_edge(
                gov_node, c_node,
                rel_type="govt_contract_award",
                confidence=0.9,
                source=t.source or "govt_tenders",
                effective_date=str(t.awarded_on or t.created_at)[:10],
                evidence={"title": (t.title or "")[:120], "value": t.value},
            )

        # 4. Recent material event links
        evs = s.execute(
            select(Event, EventSecurity)
            .join(EventSecurity, Event.event_id == EventSecurity.event_id)
            .where(Event.created_at >= cutoff, Event.materiality >= 0.45)
            .order_by(desc(Event.created_at))
            .limit(max_events)
        ).all()
        for ev, es in evs:
            sec = sec_by_id.get(es.security_id)
            if sec is None:
                continue
            c_node = f"company:{sec.country}:{sec.symbol}"
            e_node = f"event:{ev.event_id[:12]}"
            g.add_node(c_node, kind="company", market=sec.country, symbol=sec.symbol, label=sec.name or sec.symbol)
            g.add_node(e_node, kind="event", event_type=ev.event_type.value, label=(ev.headline or "")[:100])
            g.add_edge(
                e_node, c_node,
                rel_type=f"event_{ev.event_type.value.lower()}",
                confidence=round(float(ev.confidence or 0.6), 3),
                source=ev.source_tier.value if ev.source_tier else "news",
                effective_date=str(ev.event_date or ev.published_at or ev.created_at)[:10],
                evidence={"materiality": ev.materiality, "direction": ev.direction},
            )
    return g


def _node_key(kind: str, ident: str) -> str:
    return f"{kind}:{ident}"


def company_subgraph(symbol: str, *, market: str = "IN", limit: int = 25) -> dict[str, Any]:
    """Return direct relationships, sector peers, and macro/govt exposures for a company."""
    sym = symbol.strip().upper().split(".")[0]
    mkt = "IN" if market.upper() in {"IN", "INDIA"} else "US"
    g = build_knowledge_graph()
    c_node = f"company:{mkt}:{sym}"

    with SessionLocal() as s:
        sec = s.execute(
            select(Security).where(Security.country == mkt, Security.symbol == sym)
        ).scalars().first()
        sector = sec.sector if sec else None
        industry = sec.industry if sec else None

    edges_out: list[dict[str, Any]] = []
    peers: list[str] = []

    if c_node in g:
        for u, v, data in list(g.in_edges(c_node, data=True)) + list(g.out_edges(c_node, data=True)):
            other = u if v == c_node else v
            other_meta = dict(g.nodes[other])
            edges_out.append({
                "direction": "incoming" if v == c_node else "outgoing",
                "target_node": other,
                "target_kind": other_meta.get("kind"),
                "target_label": other_meta.get("label", other),
                "rel_type": data.get("rel_type"),
                "confidence": data.get("confidence"),
                "source": data.get("source"),
                "effective_date": data.get("effective_date"),
                "evidence": data.get("evidence"),
            })
            if other_meta.get("kind") == "sector":
                for p_u, _ in g.in_edges(other):
                    psym = g.nodes[p_u].get("symbol")
                    if psym and psym != sym and psym not in peers:
                        peers.append(psym)

    # Include sector-level macro/cross-market transmission links matching company's sector
    macro_exposures: list[dict[str, Any]] = []
    if sector:
        for u, v, data in g.edges(data=True):
            if g.nodes[v].get("kind") == "sector" and (
                sector.lower() in str(g.nodes[v].get("label", "")).lower()
                or str(g.nodes[v].get("label", "")).lower() in sector.lower()
            ):
                if g.nodes[u].get("kind") != "company":
                    macro_exposures.append({
                        "driver": g.nodes[u].get("label", u),
                        "rel_type": data.get("rel_type"),
                        "confidence": data.get("confidence"),
                        "source": data.get("source"),
                        "evidence": data.get("evidence"),
                    })

    return {
        "symbol": sym,
        "market": mkt,
        "sector": sector,
        "industry": industry,
        "graph_stats": {"nodes": g.number_of_nodes(), "edges": g.number_of_edges()},
        "edges": edges_out[:limit],
        "sector_peers": peers[:15],
        "macro_exposures": macro_exposures[:10],
    }


__all__ = ["build_knowledge_graph", "company_subgraph"]
