"""Ownership & dealing intelligence — shareholding patterns, bulk/
block deals, FII/DII flows.

Honesty contract:
- Shareholding snapshots are QUARTERLY reported figures — stored with
  their pattern_date, never presented as live holdings.
- Deal events are same-day disclosures; direction stays "neutral"
  (an institutional buy is not automatically bullish) — the side and
  counterparty live in evidence.
- Events dedupe on (type, headline, date) so re-polls don't duplicate.
"""
from __future__ import annotations

from datetime import date, datetime
from typing import Any

from sqlalchemy import select

from apex.db import SessionLocal, init_db
from apex.logging import get_logger
from apex.models import (
    Event,
    EventSecurity,
    EventType,
    OwnershipSnapshot,
    SourceTier,
    VerificationStatus,
)

log = get_logger("apex.intelligence.ownership")

_PROMOTER_DELTA_PP = 1.0   # percentage points — materiality floor


def _parse_quarter_end(s: str) -> date | None:
    for fmt in ("%d-%b-%Y", "%Y-%m-%d", "%d/%m/%Y"):
        try:
            return datetime.strptime(s.strip()[:11], fmt).date()
        except ValueError:
            continue
    return None


def record_shareholding(symbol: str, *, market: str = "IN"
                        ) -> dict[str, Any]:
    """Fetch quarterly pattern → upsert OwnershipSnapshot rows."""
    from apex.connectors import india_filings as conn

    res = conn.shareholding_pattern(symbol)
    if not res.ok:
        return {"symbol": symbol, "error": res.error}
    init_db()
    n_new = n_skip = 0
    with SessionLocal() as s:
        for row in res.data or []:
            qd = _parse_quarter_end(str(row.get("quarter_end", "")))
            if qd is None:
                n_skip += 1
                continue
            exists = s.execute(select(OwnershipSnapshot).where(
                OwnershipSnapshot.market == market.upper(),
                OwnershipSnapshot.symbol == symbol.upper(),
                OwnershipSnapshot.pattern_date == qd)).scalar_one_or_none()
            if exists is not None:
                n_skip += 1
                continue
            s.add(OwnershipSnapshot(
                market=market.upper(), symbol=symbol.upper(),
                pattern_date=qd,
                promoter_pct=row.get("promoter"),
                promoter_pledged_pct=row.get("promoter_pledged"),
                fii_pct=row.get("fii"), dii_pct=row.get("dii"),
                public_pct=row.get("public"),
                others_pct=row.get("others"),
                source=res.source, raw=row.get("raw") or {}))
            n_new += 1
        s.commit()
    return {"symbol": symbol, "snapshots": n_new, "skipped": n_skip}


def record_shareholding_detail(symbol: str, *, market: str = "IN"
                               ) -> dict[str, Any]:
    """Enrich OwnershipSnapshot rows with the FII/DII/Govt/Public split.

    NSE's JSON APIs only publish promoter/public/trust; the statutory
    quarterly pattern's institutional breakdown comes via the
    screener.in aggregation (see connectors/shareholding_detail.py).
    Existing rows are PATCHED only where a field is still NULL —
    reported values are never overwritten, and one page fetch covers
    the full quarterly history.
    """
    from apex.connectors import shareholding_detail as shd

    res = shd.screener_shareholding(symbol)
    if not res.ok:
        return {"symbol": symbol, "error": res.error}
    init_db()
    n_new = n_patch = 0
    with SessionLocal() as s:
        for row in res.data or []:
            qd = _parse_quarter_end(str(row.get("pattern_date", "")))
            if qd is None:
                continue
            snap = s.execute(select(OwnershipSnapshot).where(
                OwnershipSnapshot.market == market.upper(),
                OwnershipSnapshot.symbol == symbol.upper(),
                OwnershipSnapshot.pattern_date == qd)
            ).scalar_one_or_none()
            # others_pct = residual of the five screener categories
            # (bodies corporate, trusts, etc.) — derived, documented.
            # NOTE: screener's "Public" is RETAIL public only (FIIs/
            # DIIs/Govt are separate rows) — it must NOT overwrite
            # public_pct, which on the NSE path means broad non-promoter
            # holding. It stays in raw only.
            parts = [row.get(k) for k in
                     ("promoter", "fii", "dii", "government", "public")]
            others = None
            if all(p is not None for p in parts):
                resid = round(100.0 - sum(parts), 2)
                others = resid if resid >= 0 else None
            fields = {"fii_pct": row.get("fii"),
                      "dii_pct": row.get("dii"),
                      "others_pct": others}
            if snap is None:
                s.add(OwnershipSnapshot(
                    market=market.upper(), symbol=symbol.upper(),
                    pattern_date=qd,
                    promoter_pct=row.get("promoter"),
                    fii_pct=row.get("fii"), dii_pct=row.get("dii"),
                    others_pct=others,
                    source=res.source, raw=row.get("raw") or {}))
                n_new += 1
                continue
            changed = False
            for col, val in fields.items():
                if val is not None and getattr(snap, col) is None:
                    setattr(snap, col, val)
                    changed = True
            if changed:
                merged = dict(snap.raw or {})
                merged.update({"shp_detail": row.get("raw") or {},
                               "n_shareholders":
                                   row.get("n_shareholders")})
                snap.raw = merged
                snap.source = f"{snap.source}|{res.source}"
                n_patch += 1
        s.commit()
    return {"symbol": symbol, "snapshots": n_new, "patched": n_patch}


def needs_shp_detail(symbol: str, *, market: str = "IN") -> bool:
    """True when the latest snapshot lacks the institutional split —
    i.e. the screener.in detail fetch hasn't run (or a new quarter
    landed) for this symbol."""
    with SessionLocal() as s:
        row = s.execute(select(OwnershipSnapshot).where(
            OwnershipSnapshot.market == market.upper(),
            OwnershipSnapshot.symbol == symbol.upper())
            .order_by(OwnershipSnapshot.pattern_date.desc())
            .limit(1)).scalar_one_or_none()
    return row is not None and row.fii_pct is None


def latest_ownership(symbol: str, *, market: str = "IN"
                     ) -> dict[str, Any] | None:
    """Latest snapshot + QoQ deltas for briefing/research use."""
    with SessionLocal() as s:
        rows = s.execute(select(OwnershipSnapshot).where(
            OwnershipSnapshot.market == market.upper(),
            OwnershipSnapshot.symbol == symbol.upper())
            .order_by(OwnershipSnapshot.pattern_date.desc())
            .limit(2)).scalars().all()
    if not rows:
        return None
    latest, prev = rows[0], (rows[1] if len(rows) > 1 else None)
    out = {"symbol": symbol, "pattern_date": str(latest.pattern_date),
           "promoter_pct": latest.promoter_pct,
           "promoter_pledged_pct": latest.promoter_pledged_pct,
           "fii_pct": latest.fii_pct, "dii_pct": latest.dii_pct,
           "public_pct": latest.public_pct, "source": latest.source,
           "as_of_note": "quarterly reported holding, not live"}
    if prev is not None:
        def _d(a, b):
            return round(a - b, 2) if a is not None and b is not None \
                else None
        out["qoq_delta"] = {
            "promoter_pp": _d(latest.promoter_pct, prev.promoter_pct),
            "fii_pp": _d(latest.fii_pct, prev.fii_pct),
            "dii_pp": _d(latest.dii_pct, prev.dii_pct),
            "public_pp": _d(latest.public_pct, prev.public_pct),
            "prev_pattern_date": str(prev.pattern_date)}
    return out


def ownership_change_events(symbol: str, *, market: str = "IN"
                            ) -> int:
    """Emit OWNERSHIP_CHANGE events on material promoter/public deltas."""
    cur = latest_ownership(symbol, market=market)
    if not cur or "qoq_delta" not in cur:
        return 0
    d = cur["qoq_delta"]
    prom = d.get("promoter_pp")
    pub = d.get("public_pp")
    if prom is None and pub is None:
        return 0
    direction = "accumulation" if (prom or 0) > _PROMOTER_DELTA_PP or \
        (pub or 0) > _PROMOTER_DELTA_PP else \
        "distribution" if (prom or 0) < -_PROMOTER_DELTA_PP or \
        (pub or 0) < -_PROMOTER_DELTA_PP else None
    if direction is None:
        return 0
    headline = (f"{symbol} promoter/public holding {direction}: "
                f"promoter {prom:+.2f}pp, public {pub:+.2f}pp "
                f"(qtr ended {cur['pattern_date']})")
    return _emit_event(
        event_type=EventType.OWNERSHIP_CHANGE, symbol=symbol,
        headline=headline,
        event_date=_parse_quarter_end(cur["pattern_date"]),
        materiality=min(1.0, abs(prom or pub or 0) / 5.0),
        sentiment=0.3 if direction == "accumulation" else -0.3,
        direction="positive" if direction == "accumulation"
        else "negative",
        evidence={"kind": "shareholding_pattern", "qoq": d,
                  "note": "quarterly reported figures"},
        dedupe_key=f"ownchg:{symbol}:{cur['pattern_date']}")


def ingest_deals(*, market: str = "IN") -> dict[str, int]:
    """Latest bulk+block deals → dedup'd Event rows. Returns counts."""
    from apex.connectors import india_filings as conn
    from apex.intelligence.entities import resolve_symbol

    stats = {"bulk": 0, "block": 0, "events": 0, "skipped": 0}
    for kind, fn in (("bulk", conn.bulk_deals), ("block", conn.block_deals)):
        res = fn()
        if not res.ok:
            log.warning("deals_fetch_failed", kind=kind, error=res.error)
            continue
        stats[kind] = len(res.data or [])
        for r in res.data or []:
            sym = str(r.get("Symbol") or r.get("symbol") or "").strip()
            if not sym:
                stats["skipped"] += 1
                continue
            try:
                qty = float(str(r.get("Quantity Traded",
                                       r.get("quantity", 0)))
                            .replace(",", "") or 0)
            except (TypeError, ValueError):
                qty = 0.0
            try:
                price = float(str(r.get("Trade Price / Wght. Avg. Price",
                                        r.get("price", 0)))
                              .replace(",", "") or 0)
            except (TypeError, ValueError):
                price = 0.0
            side = str(r.get("Buy/Sell", r.get("buysell", ""))).upper()
            client = str(r.get("Client Name",
                               r.get("client_name", "")))[:80]
            deal_date = str(r.get("Date", r.get("date", "")))
            ev_date = _parse_quarter_end(deal_date)
            value_cr = qty * price / 1e7  # ₹ crore
            headline = (f"{kind.upper()} DEAL {sym} {side or '?'} "
                        f"{int(qty):,} @ {price:.2f} "
                        f"({value_cr:.1f} Cr) — {client}")
            et = (EventType.BULK_DEAL if kind == "bulk"
                  else EventType.BLOCK_DEAL)
            from apex.intelligence.deal_parties import classify_client
            party = classify_client(client, symbol=sym, market=market)
            created = _emit_event(
                event_type=et, symbol=sym, headline=headline[:590],
                event_date=ev_date, published_at=ev_date,
                materiality=min(1.0, max(0.3, value_cr / 50.0)),
                sentiment=0.0, direction="neutral",
                evidence={"kind": f"{kind}_deal", "side": side,
                          "client": client, "quantity": qty,
                          "price": price, "value_cr": round(value_cr, 2),
                          "trade_date": deal_date,
                          "client_class": party.get("client_class"),
                          "client_canonical": party.get("canonical"),
                          "client_symbol": party.get("client_symbol"),
                          "person_id": party.get("person_id"),
                          "note": "exchange-disclosed deal; side is "
                                  "the disclosed aggressor, not a "
                                  "conviction signal"},
                dedupe_key=f"{kind}:{sym}:{deal_date}:{client}:{side}",
                market=market)
            stats["events"] += 1 if created else 0
            stats["skipped"] += 0 if created else 1
    return stats


def _emit_event(*, event_type: EventType, symbol: str, headline: str,
                event_date, materiality: float, sentiment: float,
                direction: str, evidence: dict, dedupe_key: str,
                market: str = "IN", published_at=None) -> bool:
    """Insert an Event unless the same headline already exists."""
    from apex.intelligence.entities import resolve_symbol

    if isinstance(event_date, date) and not isinstance(
            event_date, datetime):
        event_date = datetime.combine(event_date, datetime.min.time())
    if published_at is None:
        published_at = event_date

    with SessionLocal() as s:
        dup = s.execute(select(Event).where(
            Event.headline == headline[:590],
            Event.event_type == event_type).limit(1)).scalar_one_or_none()
        if dup is not None:
            return False
        ev = Event(
            event_type=event_type, country=market.upper(),
            headline=headline[:590], summary="", event_date=event_date,
            published_at=event_date, confidence=0.85,
            materiality=materiality, sentiment=sentiment,
            direction=direction, source_tier=SourceTier.OFFICIAL_DISCLOSURE,
            verification=VerificationStatus.OFFICIALLY_CONFIRMED,
            evidence={**evidence, "dedupe_key": dedupe_key},
            model_version="ownership_v1")
        s.add(ev)
        s.flush()
        m = None
        base = symbol.upper()
        for cand in (base, f"{base}.NS", f"{base}.BO"):
            m = resolve_symbol(cand, market.upper())
            if m is not None:
                break
        if m is not None:
            s.add(EventSecurity(event_id=ev.event_id,
                                security_id=m.security_id,
                                role="affected"))
        s.commit()
        return True


def fiidii_latest() -> dict[str, Any] | None:
    """Latest FII/DII daily flow row (market-level aggregate)."""
    from apex.connectors import india_filings as conn
    res = conn.fiidii_flows()
    if not res.ok or not res.data:
        return {"error": res.error} if not res.ok else None
    return res.data[0] if isinstance(res.data, list) else res.data


def record_us_ownership(symbol: str, info: dict[str, Any] | None = None,
                        *, market: str = "US") -> dict[str, Any]:
    """Persist US insider/institutional % snapshot from yfinance info."""
    if not info:
        try:
            import yfinance as yf
            info = yf.Ticker(symbol.upper()).info or {}
        except Exception as exc:  # noqa: BLE001
            return {"symbol": symbol, "error": str(exc)[:120]}
    ins_frac = info.get("heldPercentInsiders")
    inst_frac = info.get("heldPercentInstitutions")
    if ins_frac is None and inst_frac is None:
        return {"symbol": symbol, "snapshots": 0}
    init_db()
    qd = date.today()
    ins_pct = round(float(ins_frac) * 100.0, 2) if ins_frac is not None else None
    inst_pct = round(float(inst_frac) * 100.0, 2) if inst_frac is not None else None
    pub_pct = (
        round(max(0.0, 100.0 - (ins_pct or 0.0) - (inst_pct or 0.0)), 2)
        if (ins_pct is not None or inst_pct is not None) else None
    )
    with SessionLocal() as s:
        snap = s.execute(select(OwnershipSnapshot).where(
            OwnershipSnapshot.market == market.upper(),
            OwnershipSnapshot.symbol == symbol.upper(),
            OwnershipSnapshot.pattern_date == qd,
        )).scalar_one_or_none()
        if snap is None:
            snap = OwnershipSnapshot(
                market=market.upper(), symbol=symbol.upper(), pattern_date=qd,
                promoter_pct=ins_pct, fii_pct=inst_pct, public_pct=pub_pct,
                source="yfinance.holders",
                raw={"heldPercentInsiders": ins_frac,
                     "heldPercentInstitutions": inst_frac,
                     "note": "US insider=promoter_pct, institutional=fii_pct"},
            )
            s.add(snap)
            s.commit()
            return {"symbol": symbol, "snapshots": 1}
        snap.promoter_pct = ins_pct
        snap.fii_pct = inst_pct
        snap.public_pct = pub_pct
        s.commit()
        return {"symbol": symbol, "snapshots": 0}


__all__ = ["record_shareholding", "record_shareholding_detail",
           "record_us_ownership", "latest_ownership",
           "ownership_change_events", "ingest_deals", "fiidii_latest"]
