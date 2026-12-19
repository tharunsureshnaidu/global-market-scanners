"""Government tender / contract-award intelligence.

Ingests World Bank procurement-award notices (free, keyless) into
``GovernmentContract`` rows and emits ``GOVERNMENT_TENDER`` events for
awards whose bidder resolves to a tracked security.

Honesty contract:
- WB-funded projects only — this is NOT a complete Indian tender feed
  (GeM/CPPP lack free structured APIs; documented gap).
- Bidder names are as-published strings; resolution is best-effort
  (``resolve_name`` + trailing-token trims) and NEVER invents a match.
- Unresolved awards are still stored as contract rows — the data is
  real even when the counterparty isn't a listed name we track.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Any

from sqlalchemy import select

from apex.connectors import tenders as _tenders
from apex.db import SessionLocal, init_db
from apex.logging import get_logger
from apex.models import (Event, EventSecurity, EventType,
                         GovernmentContract, Security, SourceTier,
                         VerificationStatus)

log = get_logger("apex.intelligence.tenders")

_SOURCE = "worldbank.procnotices"
_MAX_TRIMS = 4


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _parse_awarded_on(s: str | None) -> date | None:
    if not s:
        return None
    try:
        return datetime.strptime(s[:10], "%Y-%m-%d").date()
    except ValueError:
        return None


def _resolve_bidder(name: str, market: str = "IN"):
    """Best-effort name -> Security via entity resolution.

    Award strings often carry a trailing city ('PRIYA ENTERPRISES
    Kotputli jaipur'); try the full string then trim trailing tokens.
    Returns the Security row or None — never guesses.
    """
    from apex.intelligence import entities

    tokens = name.split()
    for i in range(0, min(_MAX_TRIMS, len(tokens) - 2) + 1):
        cand = " ".join(tokens[:len(tokens) - i]) if i else name
        m = entities.resolve_name(cand, country=market)
        if m is not None:
            return m
    return None


def _emit_tender_event(contract: GovernmentContract, symbol: str,
                       market: str) -> None:
    from apex.intelligence.ownership import _emit_event  # shared dedupe
    headline = (f"GOVT TENDER AWARD {symbol}: {contract.title[:120]} "
                f"({contract.agency[:60]})")
    _emit_event(
        event_type=EventType.GOVERNMENT_TENDER, symbol=symbol,
        headline=headline[:300],
        event_date=contract.awarded_on or _utcnow().date(),
        materiality=0.4, sentiment=0.1, direction="positive",
        evidence={"kind": "government_tender",
                  "contract_id": contract.contract_id,
                  "agency": contract.agency,
                  "value": contract.value,
                  "currency": contract.currency,
                  "source_url": contract.source_url},
        dedupe_key=f"tender:{contract.contract_id}:{symbol}",
        market=market)


def ingest_worldbank_tenders(*, country: str = "India", market: str = "IN",
                             days: int = 30, rows: int = 100
                             ) -> dict[str, Any]:
    """Fetch recent WB award notices -> GovernmentContract + events."""
    res = _tenders.worldbank_procnotices(country=country, rows=rows)
    if not res.ok:
        return {"error": res.error, "source": res.source}
    init_db()
    cutoff = (_utcnow().date() - timedelta(days=days))
    n_new = n_dup = n_resolved = n_events = 0
    pending_events: list[tuple[dict[str, Any], str]] = []
    with SessionLocal() as s:
        for n in res.data or []:
            aw = _parse_awarded_on(n.get("noticedate"))
            if aw is None or aw < cutoff:
                continue
            url = n.get("detail_url") or ""
            exists = s.execute(select(GovernmentContract).where(
                GovernmentContract.source_url == url)).scalar_one_or_none()
            if exists is not None:
                n_dup += 1
                continue
            bidders = n.get("bidders") or [""]
            title = (n.get("bid_description") or
                     n.get("project_name") or "")[:400]
            agency = (n.get("project_name") or "")[:290]
            value = n.get("price")
            currency = n.get("currency") or "INR"
            for bidder in bidders:
                bidder = (bidder or "").strip()
                sec = _resolve_bidder(bidder, market) if bidder else None
                if sec is not None:
                    n_resolved += 1
                contract = GovernmentContract(
                    security_id=sec.security_id if sec else None,
                    issuer_id=None,
                    agency=agency,
                    title=(f"{title} — awarded to {bidder}"
                           if bidder else title)[:500],
                    value=value, currency=currency,
                    awarded_on=aw,
                    source=_SOURCE, source_url=url,
                    verification=VerificationStatus.OFFICIALLY_CONFIRMED)
                s.add(contract)
                s.flush()
                n_new += 1
                if sec is not None:
                    pending_events.append((
                        {
                            "contract_id": contract.contract_id,
                            "title": contract.title,
                            "agency": contract.agency,
                            "value": contract.value,
                            "currency": contract.currency,
                            "source_url": contract.source_url,
                            "awarded_on": contract.awarded_on,
                        },
                        sec.symbol,
                    ))
        s.commit()
    for cdata, sym in pending_events:
        stub = GovernmentContract(**cdata)
        _emit_tender_event(stub, sym, market)
        n_events += 1
    return {"new": n_new, "dup": n_dup, "resolved": n_resolved,
            "events": n_events, "source": _SOURCE}


__all__ = ["ingest_worldbank_tenders"]
