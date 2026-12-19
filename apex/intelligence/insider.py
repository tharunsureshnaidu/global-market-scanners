"""Insider-trading & pledge intelligence — SEBI PIT Regulation-7
disclosures and promoter pledge monitors.

Honesty contract:
- Every event traces to a regulator-mandated filing (NSE
  ``corporates-pit`` / ``corporate-pledgedata``) and keeps the person,
  category, mode, quantities, values and XBRL link in evidence.
- An insider BUY is reported as a disclosed transaction — direction is
  "positive"/"negative" by side, not a conviction signal.
- Pledge percentages are REPORTED per shareholding period; the
  pct-of-promoter figure is a derived calculation and labelled as such.
- Dedupe on (symbol, person, trade window, side, qty) so re-polls of
  overlapping windows don't duplicate events.
"""
from __future__ import annotations

import re
from datetime import date, datetime
from typing import Any

from sqlalchemy import select

from apex.db import SessionLocal, init_db
from apex.logging import get_logger
from apex.models import (
    Event,
    EventSecurity,
    EventType,
    ListingStatus,
    PledgeSnapshot,
    Security,
)

log = get_logger("apex.intelligence.insider")

_PLEDGE_DELTA_PP = 1.0    # pct-of-promoter points — materiality floor

_DATE_FMTS = ("%d-%b-%Y %H:%M", "%d-%b-%Y %H:%M:%S", "%d-%b-%Y",
              "%Y-%m-%d")


def _f(v: Any) -> float | None:
    if v in (None, "", "-", "NA"):
        return None
    try:
        return float(str(v).replace(",", "").replace("%", "").strip())
    except (TypeError, ValueError):
        return None


def _d(v: Any) -> datetime | None:
    if not v:
        return None
    s = str(v).strip()
    for fmt in _DATE_FMTS:
        for cand in (s, s[:16], s[:11], s[:10]):
            try:
                return datetime.strptime(cand, fmt)
            except ValueError:
                continue
    return None


def _norm_name(name: str) -> str:
    n = re.sub(r"[^a-z0-9 ]", " ", name.lower())
    n = re.sub(r"\b(limited|ltd|private|pvt|the)\b", " ", n)
    return re.sub(r"\s+", " ", n).strip()


def _resolve_by_name(com_name: str, market: str = "IN"
                     ) -> str | None:
    """Resolve an NSE comName to a stored symbol (exact-normalised
    match only — ambiguous names stay unresolved, never guessed)."""
    target = _norm_name(com_name)
    if not target:
        return None
    with SessionLocal() as s:
        secs = s.execute(select(Security.symbol, Security.name).where(
            Security.country == market.upper(),
            Security.status == ListingStatus.ACTIVE)).all()
    matches = [sym for sym, nm in secs
               if nm and _norm_name(nm) == target]
    return matches[0] if len(matches) == 1 else None


def _event_type_for(row: dict[str, Any]) -> EventType | None:
    tt = str(row.get("tdpTransactionType") or "").lower()
    mode = str(row.get("acqMode") or "").lower()
    cat = str(row.get("personCategory") or "").lower()
    if "pledge" in tt or "pledge" in mode:
        if any(k in tt for k in ("revoc", "release", "close", "invoke")):
            return EventType.PLEDGE_REDUCTION
        return EventType.SHARE_PLEDGE
    if "buy" in tt:
        return (EventType.PROMOTER_BUY if "promoter" in cat
                else EventType.INSIDER_BUY)
    if "sell" in tt:
        return (EventType.PROMOTER_SELL if "promoter" in cat
                else EventType.INSIDER_SELL)
    return None


def ingest_insider_trades(*, days: int = 30, market: str = "IN"
                          ) -> dict[str, Any]:
    """Fetch legacy PIT disclosures → dedup'd Events.

    NOTE: ``corporates-pit`` stopped updating ~May 2026 when NSE moved
    filings to XBRL. Kept for historical backfill (pass a large ``days``);
    live ingestion uses ``ingest_insider_filings``.
    """
    from datetime import timedelta
    from apex.connectors import india_filings as conn

    today = datetime.utcnow()
    fd = (today - timedelta(days=days)).strftime("%d-%m-%Y")
    td = today.strftime("%d-%m-%Y")
    res = conn.insider_trades(from_date=fd, to_date=td)
    if not res.ok:
        return {"error": res.error}
    init_db()
    return _ingest_pit_rows(res.data or [], market=market,
                             stats={"rows": len(res.data or []),
                                    "events": 0, "skipped": 0})


# XBRL fact tag -> normalized insider-row key (PIT V2.0 taxonomy)
_XBRL_TAGS = {
    "NameOfThePerson": "acqName",
    "CategoryOfPerson": "personCategory",
    "TypeOfInstrument": "secType",
    "DisclosureUnderRegulation": "anex",
    "SecuritiesHeldPriorToAcquisitionOrDisposalNumberOfSecurity":
        "befAcqSharesNo",
    "SecuritiesHeldPriorToAcquisitionOrDisposalPercentageOfShareholding":
        "befAcqSharesPer",
    "SecuritiesAcquiredOrDisposedNumberOfSecurity": "secAcq",
    "SecuritiesAcquiredOrDisposedValueOfSecurity": "secVal",
    "SecuritiesAcquiredOrDisposedTransactionType": "tdpTransactionType",
    "SecuritiesHeldPostAcquistionOrDisposalNumberOfSecurity":
        "afterAcqSharesNo",
    "SecuritiesHeldPostAcquistionOrDisposalPercentageOfShareholding":
        "afterAcqSharesPer",
    "DateOfAllotmentAdviceOrAcquisitionOfSharesOrSaleOfSharesSpecifyFromDate":
        "acqfromDt",
    "DateOfAllotmentAdviceOrAcquisitionOfSharesOrSaleOfSharesSpecifyToDate":
        "acqtoDt",
    "DateOfIntimationToCompany": "intimDt",
    "ModeOfAcquisitionOrDisposal": "acqMode",
    "ExchangeOnWhichTheTradeWasExecuted": "exchange",
}


def _xbrl_context_to_row(facts: dict[str, list[str]], *,
                         symbol: str, company: str,
                         broadcast: str, xml_url: str) -> dict[str, Any]:
    row: dict[str, Any] = {"symbol": symbol, "company": company,
                           "date": broadcast, "xbrl": xml_url}
    for tag, key in _XBRL_TAGS.items():
        vals = facts.get(tag) or []
        row[key] = vals[0] if vals else None
    return row


def ingest_insider_filings(*, days: int = 7, market: str = "IN",
                           max_filings: int = 300) -> dict[str, Any]:
    """Live PIT feed: filing list → per-filing XBRL → events.

    Each filing's XBRL holds one context per disclosed transaction leg
    (person × instrument). Revisions are skipped — originals carry the
    canonical disclosure; corrections arrive as new originals.
    """
    from datetime import timedelta
    from apex.connectors import india_filings as conn

    today = datetime.utcnow()
    fd = (today - timedelta(days=days)).strftime("%d-%m-%Y")
    td = today.strftime("%d-%m-%Y")
    res = conn.insider_filings(from_date=fd, to_date=td)
    if not res.ok:
        return {"error": res.error}
    init_db()
    stats = {"filings": len(res.data or []), "xbrl_ok": 0,
             "xbrl_err": 0, "revised_skipped": 0, "rows": 0,
             "events": 0, "skipped": 0}
    rows: list[dict[str, Any]] = []
    with SessionLocal() as sx:
        recent_evs = sx.execute(select(Event.evidence).where(
            Event.event_type.in_([
                EventType.INSIDER_BUY, EventType.INSIDER_SELL,
                EventType.PROMOTER_BUY, EventType.PROMOTER_SELL,
                EventType.SHARE_PLEDGE, EventType.PLEDGE_REDUCTION,
            ])
        ).order_by(Event.created_at.desc()).limit(500)).scalars().all()
        seen_xbrl = {
            str(ev.get("xbrl")) for ev in recent_evs
            if isinstance(ev, dict) and ev.get("xbrl")
        }
    for f in (res.data or [])[:max_filings]:
        sub = str(f.get("typeOfSubmission") or "")
        if sub and sub.lower() not in ("original", ""):
            stats["revised_skipped"] += 1
            continue
        xml_url = str(f.get("xmlFileName") or "")
        if xml_url and xml_url in seen_xbrl:
            stats["skipped"] += 1
            continue
        if not xml_url:
            stats["xbrl_err"] += 1
            continue
        xr = conn.insider_xbrl_facts(xml_url)
        if not xr.ok or not isinstance(xr.data, dict):
            stats["xbrl_err"] += 1
            continue
        stats["xbrl_ok"] += 1
        sym = str(f.get("symbol") or xr.data.get("symbol") or "")
        company = str(f.get("companyName") or xr.data.get("company") or "")
        broadcast = str(f.get("broadcastDateTime") or "")
        for facts in (xr.data.get("contexts") or {}).values():
            rows.append(_xbrl_context_to_row(
                facts, symbol=sym, company=company,
                broadcast=broadcast, xml_url=xml_url))
    stats["rows"] = len(rows)
    out = _ingest_pit_rows(rows, market=market, stats=stats)
    out.update({k: stats[k] for k in
                ("filings", "xbrl_ok", "xbrl_err", "revised_skipped")})
    return out


def _ingest_pit_rows(rows: list[dict[str, Any]], *, market: str,
                     stats: dict[str, Any]) -> dict[str, Any]:
    from apex.intelligence.ownership import _emit_event

    for row in rows:
        sym = str(row.get("symbol") or "").strip().upper()
        if not sym:
            stats["skipped"] += 1
            continue
        pub = _d(row.get("date"))
        et = _event_type_for(row)
        if et is None:
            stats["skipped"] += 1
            continue
        person = str(row.get("acqName") or "")[:120]
        cat = str(row.get("personCategory") or "")[:60]
        mode = str(row.get("acqMode") or "")[:60]
        qty = _f(row.get("secAcq")) or 0.0
        value = _f(row.get("secVal")) or 0.0
        value_cr = value / 1e7
        trade_from = _d(row.get("acqfromDt"))
        trade_to = _d(row.get("acqtoDt"))
        ev_date = trade_to or trade_from or pub
        side = ("BUY" if et in (EventType.INSIDER_BUY,
                                EventType.PROMOTER_BUY,
                                EventType.SHARE_PLEDGE)
                else "SELL")
        headline = (f"{et.value.upper().replace('_', ' ')} {sym} "
                    f"{side} {int(qty):,} @ ₹{value:,.0f} "
                    f"— {person} ({cat})")
        created = _emit_event(
            event_type=et, symbol=sym, headline=headline[:590],
            event_date=ev_date, published_at=pub,
            materiality=min(1.0, max(0.2, value_cr / 20.0)),
            sentiment=0.3 if side == "BUY" else -0.3,
            direction="positive" if side == "BUY" else "negative",
            evidence={
                "kind": "insider_trading_pit", "person": person,
                "person_category": cat, "mode": mode,
                "regulation": row.get("anex"),
                "quantity": qty, "value_inr": value,
                "value_cr": round(value_cr, 2),
                "shares_before": _f(row.get("befAcqSharesNo")),
                "pct_before": _f(row.get("befAcqSharesPer")),
                "shares_after": _f(row.get("afterAcqSharesNo")),
                "pct_after": _f(row.get("afterAcqSharesPer")),
                "trade_from": str(row.get("acqfromDt") or ""),
                "trade_to": str(row.get("acqtoDt") or ""),
                "intimation_date": str(row.get("intimDt") or ""),
                "xbrl": row.get("xbrl"),
                "note": "SEBI PIT Reg-7 disclosed transaction; "
                        "disclosure, not a conviction signal"},
            dedupe_key=(f"pit:{sym}:{person}:{row.get('acqfromDt')}:"
                        f"{row.get('acqtoDt')}:{row.get('tdpTransactionType')}"
                        f":{qty}"),
            market=market)
        stats["events" if created else "skipped"] += 1
    return stats


def ingest_sast_filings(*, market: str = "IN") -> dict[str, Any]:
    """Ingest SEBI SAST Regulation-29 promoter & substantial deals."""
    from apex.connectors import india_filings as conn
    from apex.intelligence.ownership import _emit_event

    res = conn.sast_reg29()
    if not res.ok:
        return {"error": res.error}
    init_db()
    stats = {"rows": len(res.data or []), "events": 0, "skipped": 0}
    for row in res.data or []:
        sym = str(row.get("symbol") or "").strip().upper()
        if not sym:
            stats["skipped"] += 1
            continue
        acq_type = str(row.get("acqSaleType") or "").lower()
        is_sale = any(k in acq_type for k in ("sale", "dispos", "sell"))
        is_prom = str(row.get("promoterType") or "").upper() == "Y"
        et = (
            (EventType.PROMOTER_SELL if is_sale else EventType.PROMOTER_BUY)
            if is_prom else
            (EventType.INSIDER_SELL if is_sale else EventType.INSIDER_BUY)
        )
        qty = _f(row.get("noOfShareSale" if is_sale else "noOfShareAcq")) or 0.0
        pct_after = _f(row.get("totAftShare"))
        person = str(row.get("acquirerName") or "")[:120]
        dt_str = str(row.get("sysTime") or row.get("timestamp") or row.get("acquirerDate") or "")
        pub = _d(dt_str)
        side = "SELL" if is_sale else "BUY"
        reg = str(row.get("regType") or "Reg29")
        headline = (
            f"SAST {reg} {sym} {side} {int(qty):,} shares"
            + (f" (post={pct_after:.2f}%)" if pct_after is not None else "")
            + f" — {person}"
        )
        created = _emit_event(
            event_type=et, symbol=sym, headline=headline[:590],
            event_date=pub, published_at=pub,
            materiality=min(1.0, max(0.3, (pct_after or 1.0) / 10.0)),
            sentiment=-0.35 if is_sale else 0.35,
            direction="negative" if is_sale else "positive",
            evidence={
                "kind": "sast_reg29", "person": person,
                "promoter": is_prom, "mode": str(row.get("acquisitionMode") or ""),
                "regulation": reg, "quantity": qty,
                "post_holding_pct": pct_after,
                "attachment": row.get("attachement"),
                "note": "SEBI SAST Reg-29 disclosure",
            },
            dedupe_key=f"sast29:{sym}:{person}:{dt_str}:{side}:{int(qty)}",
            market=market,
        )
        stats["events" if created else "skipped"] += 1
    return stats


def _sync_ownership_pledge(symbol: str, as_of_d: date, pct_prom: float | None, *, market: str = "IN") -> None:
    if pct_prom is None:
        return
    from apex.models import OwnershipSnapshot
    with SessionLocal() as s:
        snap = s.execute(select(OwnershipSnapshot).where(
            OwnershipSnapshot.market == market.upper(),
            OwnershipSnapshot.symbol == symbol.upper(),
            OwnershipSnapshot.pattern_date == as_of_d,
        )).scalar_one_or_none()
        if snap is not None and snap.promoter_pledged_pct is None:
            snap.promoter_pledged_pct = pct_prom
            s.commit()


def ingest_pledge_data(*, market: str = "IN",
                       symbols: list[str] | None = None) -> dict[str, Any]:
    """Fetch pledge monitor -> upsert PledgeSnapshot -> change events.

    When NSE's legacy ``corporate-pledgedata`` endpoint returns empty rows,
    falls back to statutory SHP XBRL pledge facts for ``symbols``.
    """
    from apex.connectors import india_filings as conn
    from apex.intelligence.ownership import _emit_event

    res = conn.pledge_data()
    if not res.ok:
        return {"error": res.error}
    init_db()
    rows = res.data or []
    stats = {"rows": len(rows), "snapshots": 0,
             "unresolved": 0, "events": 0, "xbrl_checked": 0}
    if not rows and symbols:
        touched_x: set[str] = set()
        with SessionLocal() as s:
            for raw_sym in symbols:
                sym = raw_sym.strip().upper().split(".")[0]
                if not sym:
                    continue
                xr = conn.shp_xbrl_pledge(sym, max_quarters=2)
                stats["xbrl_checked"] += 1
                if not xr.ok or not xr.data:
                    continue
                for xrow in xr.data:
                    as_of = _d(xrow.get("as_of"))
                    if as_of is None:
                        continue
                    snap = s.execute(select(PledgeSnapshot).where(
                        PledgeSnapshot.market == market.upper(),
                        PledgeSnapshot.symbol == sym,
                        PledgeSnapshot.as_of == as_of.date(),
                    )).scalar_one_or_none()
                    if snap is None:
                        snap = PledgeSnapshot(
                            market=market.upper(), symbol=sym,
                            as_of=as_of.date(), source=xr.source,
                        )
                        s.add(snap)
                        stats["snapshots"] += 1
                    snap.pledged_shares = xrow.get("pledged_shares")
                    snap.pct_of_total = xrow.get("pct_of_total")
                    snap.pct_of_promoter = xrow.get("pct_of_promoter")
                    snap.promoter_shares = xrow.get("promoter_shares")
                    snap.broadcast_at = _d(xrow.get("broadcast_at"))
                    snap.raw = {"xbrl": xrow.get("xbrl")}
                    stats["rows"] += 1
                    touched_x.add(sym)
            s.commit()
        for sym in sorted(touched_x):
            stats["events"] += pledge_change_events(sym, market=market)
            with SessionLocal() as sx:
                latest_p = sx.execute(select(PledgeSnapshot).where(
                    PledgeSnapshot.market == market.upper(),
                    PledgeSnapshot.symbol == sym,
                ).order_by(PledgeSnapshot.as_of.desc()).limit(1)).scalar_one_or_none()
            if latest_p is not None:
                _sync_ownership_pledge(sym, latest_p.as_of, latest_p.pct_of_promoter, market=market)
        return stats
    touched: set[str] = set()
    with SessionLocal() as s:
        for row in res.data or []:
            com = str(row.get("comName") or "")
            sym = _resolve_by_name(com, market)
            if sym is None:
                stats["unresolved"] += 1
                continue
            as_of = _d(row.get("shp"))
            if as_of is None:
                stats["unresolved"] += 1
                continue
            pledged = _f(row.get("numSharesPledged"))
            prom_shares = _f(row.get("totPromoterHolding"))
            pct_prom = (round(pledged / prom_shares * 100, 2)
                        if pledged is not None and prom_shares else None)
            snap = s.execute(select(PledgeSnapshot).where(
                PledgeSnapshot.market == market.upper(),
                PledgeSnapshot.symbol == sym,
                PledgeSnapshot.as_of == as_of.date())).scalar_one_or_none()
            if snap is None:
                snap = PledgeSnapshot(market=market.upper(), symbol=sym,
                                      as_of=as_of.date(), source=res.source)
                s.add(snap)
                stats["snapshots"] += 1
            snap.pledged_shares = pledged
            snap.collateral_shares = _f(row.get("sharesCollateral"))
            snap.pct_of_total = _f(row.get("percSharesPledged"))
            snap.pct_of_promoter = pct_prom
            snap.promoter_shares = prom_shares
            snap.broadcast_at = _d(row.get("broadcastDt"))
            snap.raw = {str(k): str(v) for k, v in row.items()
                        if k != "comName"}
            touched.add(sym)
        s.commit()
    for sym in sorted(touched):
        stats["events"] += pledge_change_events(sym, market=market)
    return stats


def pledge_change_events(symbol: str, *, market: str = "IN"
                         ) -> int:
    """Emit SHARE_PLEDGE / PLEDGE_REDUCTION on material QoQ deltas."""
    from apex.intelligence.ownership import _emit_event

    with SessionLocal() as s:
        rows = s.execute(select(PledgeSnapshot).where(
            PledgeSnapshot.market == market.upper(),
            PledgeSnapshot.symbol == symbol.upper())
            .order_by(PledgeSnapshot.as_of.desc()).limit(2)
            ).scalars().all()
    if len(rows) < 2:
        return 0
    latest, prev = rows
    if latest.pct_of_promoter is None or prev.pct_of_promoter is None:
        return 0
    delta = latest.pct_of_promoter - prev.pct_of_promoter
    if abs(delta) < _PLEDGE_DELTA_PP:
        return 0
    rising = delta > 0
    et = EventType.SHARE_PLEDGE if rising else EventType.PLEDGE_REDUCTION
    headline = (f"{symbol} promoter pledge {'rise' if rising else 'cut'}: "
                f"{prev.pct_of_promoter:.2f}% -> "
                f"{latest.pct_of_promoter:.2f}% of promoter holding "
                f"(as of {latest.as_of})")
    return 1 if _emit_event(
        event_type=et, symbol=symbol, headline=headline[:590],
        event_date=datetime.combine(latest.as_of, datetime.min.time()),
        materiality=min(1.0, abs(delta) / 10.0),
        sentiment=-0.4 if rising else 0.3,
        direction="negative" if rising else "positive",
        evidence={"kind": "pledge_monitor",
                  "pct_of_promoter_prev": prev.pct_of_promoter,
                  "pct_of_promoter_now": latest.pct_of_promoter,
                  "delta_pp": round(delta, 2),
                  "pct_of_total": latest.pct_of_total,
                  "pledged_shares": latest.pledged_shares,
                  "as_of": str(latest.as_of),
                  "note": "reported pledge level; pct_of_promoter is "
                          "derived (pledged/promoter shares)"},
        dedupe_key=f"pledge:{symbol}:{latest.as_of}:{et.value}",
        market=market) else 0


def insider_history(symbol: str, *, days: int = 365,
                    market: str = "IN") -> list[dict[str, Any]]:
    """Recent insider/pledge events for one symbol (API/briefing)."""
    types = [EventType.INSIDER_BUY, EventType.INSIDER_SELL,
             EventType.PROMOTER_BUY, EventType.PROMOTER_SELL,
             EventType.SHARE_PLEDGE, EventType.PLEDGE_REDUCTION]
    since = datetime.utcnow() - _td(days)
    with SessionLocal() as s:
        sec = s.execute(select(Security).where(
            Security.symbol == symbol.upper(),
            Security.country == market.upper())).scalars().first()
        if sec is None:
            return []
        evs = s.execute(select(Event).join(
            EventSecurity, EventSecurity.event_id == Event.event_id).where(
            EventSecurity.security_id == sec.security_id,
            Event.event_type.in_(types),
            (Event.event_date >= since) |
            (Event.published_at >= since))
            .order_by(Event.event_date.desc().nullslast())
            .limit(100)).scalars().all()
    return [{"event_id": e.event_id, "type": e.event_type.value,
             "headline": e.headline[:200], "event_date": str(e.event_date),
             "materiality": round(e.materiality, 3),
             "direction": e.direction,
             "person": (e.evidence or {}).get("person"),
             "value_cr": (e.evidence or {}).get("value_cr")}
            for e in evs]


def pledge_history(symbol: str, *, market: str = "IN"
                   ) -> list[dict[str, Any]]:
    """Pledge snapshots for one symbol, newest first."""
    with SessionLocal() as s:
        rows = s.execute(select(PledgeSnapshot).where(
            PledgeSnapshot.market == market.upper(),
            PledgeSnapshot.symbol == symbol.upper())
            .order_by(PledgeSnapshot.as_of.desc()).limit(12)
            ).scalars().all()
    return [{"as_of": str(r.as_of), "pct_of_promoter": r.pct_of_promoter,
             "pct_of_total": r.pct_of_total,
             "pledged_shares": r.pledged_shares,
             "collateral_shares": r.collateral_shares,
             "derived_note": "pct_of_promoter = pledged/promoter shares"}
            for r in rows]


def insider_summary(*, days: int = 7, market: str = "IN"
                    ) -> dict[str, Any]:
    """Market-wide insider-activity digest for briefings/API."""
    types = [EventType.INSIDER_BUY, EventType.INSIDER_SELL,
             EventType.PROMOTER_BUY, EventType.PROMOTER_SELL,
             EventType.SHARE_PLEDGE, EventType.PLEDGE_REDUCTION]
    since = datetime.utcnow() - _td(days)
    with SessionLocal() as s:
        evs = s.execute(select(Event).where(
            Event.event_type.in_(types),
            Event.country == market.upper(),
            (Event.event_date >= since) |
            (Event.published_at >= since))
            .order_by(Event.materiality.desc()).limit(50)
            ).scalars().all()
    buys = sum(1 for e in evs if e.direction == "positive")
    sells = sum(1 for e in evs if e.direction == "negative")
    return {"days": days, "market": market.upper(),
            "n_events": len(evs), "n_buy_side": buys, "n_sell_side": sells,
            "top": [{"type": e.event_type.value,
                     "headline": e.headline[:160],
                     "materiality": round(e.materiality, 3)}
                    for e in evs[:10]]}


def _td(days: int):
    from datetime import timedelta
    return timedelta(days=days)


__all__ = ["ingest_insider_trades", "ingest_pledge_data",
           "pledge_change_events", "insider_history", "pledge_history",
           "insider_summary"]
