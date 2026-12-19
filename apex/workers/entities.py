"""Worker 9 — entity resolution.

Backfills security links on news items/events whose classification mentioned
companies but didn't resolve (symbols added to master after ingest, alias
updates, etc.). Also resolves issuer-level links for events.
"""

from __future__ import annotations

from sqlalchemy import select

from apex.db import SessionLocal
from apex.intelligence.entities import (
    candidate_symbols_from_text,
    resolve_all,
    resolve_mention,
)
from apex.logging import get_logger
from apex.models import Event, EventSecurity, NewsItem
from apex.workers.base import Schedule, Worker

log = get_logger("apex.workers.entities")


class EntityResolutionWorker(Worker):
    name = "entity_resolution"
    description = "Resolve mentioned companies -> security_id links"
    schedule = Schedule(kind="interval", seconds=600)

    def run(self) -> None:
        resolved_events = resolved_items = 0
        with SessionLocal() as s:
            # Events without any security links
            events = s.execute(
                select(Event).where(~Event.securities.any())
            ).scalars().all()
            for ev in events:
                if self.stop_requested:
                    break
                cls_mentions = (ev.evidence or {}).get("companies_mentioned", [])
                mentions = list(cls_mentions)
                if not mentions:
                    text = f"{ev.headline} {ev.summary}"
                    mentions = candidate_symbols_from_text(text)
                matches = resolve_all(mentions, ev.country)
                for m in matches:
                    s.add(EventSecurity(
                        event_id=ev.event_id, security_id=m.security_id,
                        role="affected",
                    ))
                if matches:
                    resolved_events += 1
            s.commit()

            # News items: stamp resolved security ids into classification for
            # downstream consumers. NOTE: do NOT set processed=True — that flag
            # belongs to the ollama worker, which creates events. Marking here
            # would silently drop items from the LLM/event pipeline.
            items = s.execute(
                select(NewsItem)
                .where(NewsItem.processed == False)  # noqa: E712
                .limit(500)
            ).scalars().all()
            for item in items:
                cls = item.classification or {}
                mentions = cls.get("companies_mentioned") or []
                if not mentions:
                    mentions = candidate_symbols_from_text(
                        f"{item.title} {item.content[:2000]}"
                    )
                mkt = cls.get("market") or cls.get("country")
                mkt_arg = mkt if mkt in {"IN", "US"} else None
                matches = resolve_all(mentions, mkt_arg)
                cls["resolved_securities"] = [
                    {"security_id": m.security_id, "symbol": m.symbol,
                     "confidence": m.confidence, "via": m.via}
                    for m in matches
                ]
                item.classification = cls
                resolved_items += 1
            s.commit()
        self.checkpoint("last", {"events": resolved_events,
                                 "items": resolved_items})
        self.logger.info("entity_resolution_run", events=resolved_events,
                         items=resolved_items)
