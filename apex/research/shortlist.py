"""A dated stock research shortlist assembled from the local evidence store."""

from __future__ import annotations

import re
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from math import isfinite
from urllib.parse import quote, urlparse
from zoneinfo import ZoneInfo

from sqlalchemy import or_, select

from apex.analysis import prices
from apex.core.markets import MARKETS
from apex.db import SessionLocal
from apex.models import (
    Document, Event, EventSecurity, EventType, FundamentalSnapshot, GovernmentContract,
    NewsItem, OwnershipSnapshot, PledgeSnapshot, PolicyExposure, RecommendationSnapshot,
    Relationship, Security, SourceTier, VerificationStatus,
)

CANDIDATE_LIMIT = 80
BUSINESS_METRICS = ("revenue_growth", "earnings_growth", "profit_margin", "roe", "fcf")
METRICS = (*BUSINESS_METRICS, "pe_ratio", "forward_pe", "pb_ratio")
OWNERSHIP_EVENTS = {
    EventType.PROMOTER_BUY, EventType.PROMOTER_SELL, EventType.INSIDER_BUY,
    EventType.INSIDER_SELL, EventType.SHARE_PLEDGE, EventType.PLEDGE_REDUCTION,
    EventType.OWNERSHIP_CHANGE,
}
PUBLIC_EXPOSURE_EVENTS = {
    EventType.GOVERNMENT_TENDER, EventType.POLICY_CHANGE,
    EventType.REGULATORY_APPROVAL, EventType.REGULATORY_ACTION,
}
OUTLOOK = {
    EventType.ORDER_WIN.value: "Check the next filing for delivery milestones, margins and cash collection on the announced order.",
    EventType.CONTRACT_AWARD.value: "Check whether the disclosed contract converts into revenue and cash at viable margins.",
    EventType.CAPACITY_EXPANSION.value: "Check utilization and cash generation after the announced expansion.",
    EventType.REGULATORY_APPROVAL.value: "Check commercialization milestones and realized sales after the disclosed approval.",
    EventType.PRODUCT_LAUNCH.value: "Check whether the launched product gains demand and contributes to margins.",
}
RISK_TYPES = {
    EventType.PROMOTER_SELL.value, EventType.SHARE_PLEDGE.value,
    EventType.REGULATORY_ACTION.value, EventType.AUDITOR_RESIGNATION.value,
    EventType.LITIGATION.value, EventType.CASHFLOW_DETERIORATION.value,
}


def _number(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value) else None


def _url(value):
    if not isinstance(value, str):
        return None
    try:
        parsed = urlparse(value)
        if parsed.scheme in {"https", "http"} and parsed.hostname and not parsed.username:
            return value
    except ValueError:
        pass
    return None


def _official(url):
    host = urlparse(url or "").hostname or ""
    return host == "sec.gov" or host.endswith((
        ".gov", ".gov.in", ".nic.in", ".nseindia.com", ".nseindia.in",
        ".bseindia.com", ".worldbank.org",
    ))


def _field_url(data):
    return next((link for key in ("url", "source_url", "filing_url", "xbrl")
                 if (link := _url((data or {}).get(key)))), None)


def _filings_url(security):
    cik = str((security.provider_refs or {}).get("cik") or "")
    if cik.isdecimal():
        return f"https://www.sec.gov/edgar/browse/?CIK={quote(cik)}"
    if security.country == "IN" and security.exchange.startswith("NSE"):
        return ("https://www.nseindia.com/companies-listing/corporate-filings-announcements"
                f"?symbol={quote(security.symbol)}")
    return None


def _ownership_url(security):
    if security.country == "IN" and security.exchange.startswith("NSE"):
        return ("https://www.nseindia.com/companies-listing/corporate-filings-shareholding-pattern"
                f"?symbol={quote(security.symbol)}")
    return _filings_url(security)


def _fundamental(row, security):
    if row is None:
        return None
    metrics = {key: value for key in METRICS if (value := _number(row.metrics.get(key))) is not None}
    quote_source = row.source == "yfinance.info"
    url = (f"https://finance.yahoo.com/quote/{quote(security.yf_symbol, safe='')}/financials/"
           if quote_source else (_field_url(row.metrics) or _filings_url(security)))
    return {
        "metrics": metrics, "source": row.source, "url": url, "snapshot_id": row.snap_id,
        "period_end": row.period_end.isoformat() if not quote_source else None,
        "retrieved_at": row.retrieved_at.date().isoformat(),
        "basis": "Provider snapshot" if quote_source else row.metric_set,
    }


def _ownership(security, snapshots, pledge):
    if not snapshots and not pledge:
        return None
    result = {"url": _ownership_url(security)}
    if snapshots:
        latest, *previous = snapshots
        keys = ("promoter_pct", "fii_pct", "dii_pct", "promoter_pledged_pct")
        values = {key: _number(getattr(latest, key)) for key in keys}
        prior = previous[0] if previous else None
        result.update({
            "date": latest.pattern_date.isoformat(), "source": latest.source,
            "values": {key: val for key, val in values.items() if val is not None},
            "prior_date": prior.pattern_date.isoformat() if prior else None,
            "change_pp": {
                key: round(val - old, 3) for key, val in values.items()
                if prior and val is not None and (old := _number(getattr(prior, key))) is not None
            },
        })
    if pledge:
        result["pledge"] = {
            "date": pledge.as_of.isoformat(), "source": pledge.source,
            "pct_of_promoter": _number(pledge.pct_of_promoter),
            "pct_of_total": _number(pledge.pct_of_total),
            "url": _field_url(pledge.raw),
        }
    return result


def _issuer_named(title, security):
    # Ticker tokens alone cause collisions (e.g. BSE in other companies' news).
    def normalize(value):
        return " ".join(re.findall(r"[a-z0-9]+", value.lower()))

    cleaned = normalize(security.name)
    cleaned = re.sub(r"(?: (?:limited|ltd|inc|corp|plc|co|company|holdings))+$", "", cleaned)
    if len(cleaned) >= 5 and f" {cleaned} " in f" {normalize(title)} ":
        return True
    symbol = re.escape(security.symbol)
    return bool(re.match(rf"^(?:{symbol} files\b|(?:INSIDER (?:BUY|SELL)|PROMOTER (?:BUY|SELL)|"
                         rf"BULK DEAL|BLOCK DEAL|SHARE PLEDGE) {symbol}\b)", title, re.I))


def _event_card(event, item, document, security):
    if event.verification == VerificationStatus.CONTRADICTED or event.source_tier in {
        SourceTier.RUMOUR, SourceTier.MODEL_GENERATED
    }:
        return None
    evidence = event.evidence or {}
    title = (document.title if document else item.title if item else evidence.get("title")) or event.headline
    if ((not document or document.security_id != security.security_id)
            and not _issuer_named(title, security)):
        return None
    link = _url(document.url if document else item.url if item else None) or _field_url(evidence)
    if not link:
        return None
    if (evidence.get("kind") or "") == "insider_trading_pit":
        title = f"{security.symbol} · {event.event_type.value.replace('_', ' ')} disclosure"
    source = (document.source if document else item.publisher if item else evidence.get("publisher")) or urlparse(link).hostname
    return {
        "title": title, "url": link, "source": source,
        "date": event.published_at.date().isoformat(), "type": event.event_type.value,
        "status": "Public disclosure" if event.source_tier == SourceTier.OFFICIAL_DISCLOSURE and _official(link) else "Reported",
        "direction": event.direction, "event_id": event.event_id,
    }


def _public_records(session, securities, today, as_of):
    ids = [sec.security_id for sec in securities]
    issuers = defaultdict(list)
    for sec in securities:
        if sec.issuer_id:
            issuers[sec.issuer_id].append(sec.security_id)
    records = defaultdict(list)
    contracts = session.scalars(select(GovernmentContract).where(
        or_(GovernmentContract.security_id.in_(ids), GovernmentContract.issuer_id.in_(issuers)),
        GovernmentContract.awarded_on >= today - timedelta(days=365),
        GovernmentContract.awarded_on <= today, GovernmentContract.created_at <= as_of,
    ).order_by(GovernmentContract.awarded_on.desc()))
    for row in contracts:
        url = _url(row.source_url)
        if not url or not _official(url):
            continue
        # Procurement notices can predate signed contracts or revenue recognition.
        targets = [row.security_id] if row.security_id in ids else issuers.get(row.issuer_id, [])
        for key in targets:
            records[key].append({"type": "Procurement notice", "title": row.title.split(" — awarded to ", 1)[0],
                                 "source": row.source, "url": url, "date": row.awarded_on.isoformat()})

    policies = session.scalars(select(PolicyExposure).where(
        PolicyExposure.security_id.in_(ids), PolicyExposure.created_at <= as_of,
        or_(PolicyExposure.valid_from.is_(None), PolicyExposure.valid_from <= today),
    ).order_by(PolicyExposure.created_at.desc()))
    for row in policies:
        url = _field_url(row.evidence) or _url(row.source)
        if url and _official(url):
            records[row.security_id].append({
                "type": "Policy exposure assessment", "title": row.policy,
                "source": row.source, "url": url,
                "date": row.valid_from.isoformat() if row.valid_from else None,
            })

    relationships = session.scalars(select(Relationship).where(
        Relationship.created_at <= as_of,
        Relationship.rel_type.in_(("political", "government", "policy", "public_office")),
        or_(Relationship.from_security_id.in_(ids), Relationship.to_security_id.in_(ids),
            Relationship.from_issuer_id.in_(issuers), Relationship.to_issuer_id.in_(issuers)),
        or_(Relationship.valid_from.is_(None), Relationship.valid_from <= today),
        or_(Relationship.valid_to.is_(None), Relationship.valid_to >= today),
    ).order_by(Relationship.created_at.desc()))
    for row in relationships:
        url = _field_url(row.evidence) or _url(row.source)
        if (not row.mechanism or not url or not _official(url)
                or (row.evidence or {}).get("verification") != "officially_confirmed"):
            continue
        targets = ({row.from_security_id, row.to_security_id}
                   | set(issuers.get(row.from_issuer_id, []))
                   | set(issuers.get(row.to_issuer_id, [])))
        for key in targets.intersection(ids):
            records[key].append({
                "type": "Recorded relationship", "title": row.mechanism,
                "source": row.source, "url": url,
                "date": row.valid_from.isoformat() if row.valid_from else None,
            })
    return records


def _case(metrics, setup, news, ownership, policy):
    reasons = []
    growth, margin = metrics.get("revenue_growth"), metrics.get("profit_margin")
    if growth is not None and growth > 0:
        reasons.append(f"Provider revenue growth of {growth:+.1%}.")
    if margin is not None and margin > 0:
        reasons.append(f"Provider net profit margin of {margin:.1%}.")
    elif metrics.get("roe", 0) > 0:
        reasons.append(f"Provider return on equity of {metrics['roe']:.1%}.")
    elif metrics.get("fcf", 0) > 0:
        reasons.append("Provider data shows positive free cash flow.")
    signal = (setup.get("evidence") or {}).get("signal") or {}
    if signal.get("above_sma200") is True:
        reasons.append("Price is above its 200-session moving average.")
    else:
        reasons.append(f"Daily scanner score {setup['score']:.1f}/100.")
    if ownership and ownership.get("change_pp", {}).get("promoter_pct", 0) > 0:
        reasons.append("Promoter ownership rose between the two reported periods.")
    catalyst = next((event for event in news if event["status"] == "Public disclosure"
                     and event["type"] in OUTLOOK), None)
    if catalyst:
        reasons.append("Recent disclosure to track: " + catalyst["title"][:140])

    prospect = next((OUTLOOK[n["type"]] for n in news
                     if n["status"] == "Public disclosure" and n["type"] in OUTLOOK), None)
    if prospect is None:
        prospect = ("The next filing needs to show that reported sales growth is translating into sustainable margins and cash flow."
                    if growth is not None and growth > 0 else
                    "Watch the next filing for improving sales and evidence that profitability can hold.")
    risks = []
    if growth is not None and growth < 0:
        risks.append(f"Provider revenue growth is negative ({growth:.1%}).")
    if margin is not None and margin < 0:
        risks.append(f"Provider data shows a net loss margin ({margin:.1%}).")
    if "fcf" in metrics and metrics["fcf"] < 0:
        risks.append("Free cash flow is negative in the provider snapshot.")
    valuation = _number((setup["components"] or {}).get("valuation"))
    if valuation is not None and valuation < 35:
        risks.append("The scanner's valuation component is weak. Check multiples against peers.")
    for event in news:
        if event["type"] in RISK_TYPES:
            risks.append("Review the linked " + event["type"].replace("_", " ") + " report.")
    if policy:
        risks.append("Check the scope and financial significance of each public record. Exposure alone gives no estimate of upside.")
    invalidation = (setup.get("evidence") or {}).get("invalidation") or {}
    stop = _number(invalidation.get("stop"))
    if stop is not None and stop > 0:
        risks.append(f"A daily close below {stop:,.2f} {MARKETS[setup['country']].currency} would weaken the scanner's technical case.")
    if not risks:
        risks.append("A deterioration in sales, margins, or cash conversion would weaken the case.")
    return reasons, prospect, risks


def market_shortlist(code, now, limit, scored_candidates):
    """Apply evidence gates to a bounded set of latest scored equity listings."""
    adapter = MARKETS[code]
    today = now.astimezone(ZoneInfo(adapter.timezone)).date()
    benchmark = prices.load(code, adapter.benchmark_symbol)
    session_date = benchmark["date"].iloc[-1].date() if not benchmark.empty else None
    output = {"market": code, "benchmark": adapter.benchmark_symbol,
              "price_date": session_date.isoformat() if session_date else None, "candidates": []}
    if session_date is None or not 0 <= (today - session_date).days <= 7:
        output["unavailable_reason"] = "Recent benchmark prices unavailable"
        return output

    as_of = now.astimezone(timezone.utc).replace(tzinfo=None)
    with SessionLocal() as session:
        latest_brief = session.scalars(select(RecommendationSnapshot).where(
            RecommendationSnapshot.market == code, RecommendationSnapshot.task == "morning_briefing",
            RecommendationSnapshot.horizon == "20d", RecommendationSnapshot.created_at <= as_of,
        ).order_by(RecommendationSnapshot.as_of_date.desc(), RecommendationSnapshot.created_at.desc()).limit(1)).first()
        brief = ((latest_brief.payload or {}).get("briefing") or {}) if latest_brief else {}
        recommendation = brief.get("recommendation") or {}
        brief_date = ((recommendation.get("evidence") or {}).get("forecast_inputs") or {}).get("return_distribution_date")
        briefing_symbol = recommendation.get("symbol") if brief_date == output["price_date"] else None

        setups = scored_candidates()
        if briefing_symbol:
            setups.extend(scored_candidates(briefing_symbol))
        rows = {row["security_id"]: row for row in setups if row["price_as_of"] == output["price_date"]}
        if not rows:
            return output
        securities = list(session.scalars(select(Security).where(Security.security_id.in_(rows))))
        ids = list(rows)
        fundamentals = defaultdict(list)
        for rec in session.scalars(select(FundamentalSnapshot).where(
            FundamentalSnapshot.security_id.in_(ids), FundamentalSnapshot.retrieved_at <= as_of,
            FundamentalSnapshot.retrieved_at >= as_of - timedelta(days=180),
            FundamentalSnapshot.period_end <= today,
        ).order_by(FundamentalSnapshot.retrieved_at.desc(), FundamentalSnapshot.snap_id)):
            fundamentals[rec.security_id].append(rec)
        symbols = [sec.symbol for sec in securities]
        holdings = defaultdict(list)
        for rec in session.scalars(select(OwnershipSnapshot).where(
            OwnershipSnapshot.market == code, OwnershipSnapshot.symbol.in_(symbols),
            OwnershipSnapshot.pattern_date <= today, OwnershipSnapshot.retrieved_at <= as_of,
        ).order_by(OwnershipSnapshot.pattern_date.desc(), OwnershipSnapshot.snap_id)):
            if len(holdings[rec.symbol]) < 2:
                holdings[rec.symbol].append(rec)
        pledge = {}
        for rec in session.scalars(select(PledgeSnapshot).where(
            PledgeSnapshot.market == code, PledgeSnapshot.symbol.in_(symbols),
            PledgeSnapshot.as_of <= today, PledgeSnapshot.retrieved_at <= as_of,
        ).order_by(PledgeSnapshot.as_of.desc(), PledgeSnapshot.pledge_id)):
            pledge.setdefault(rec.symbol, rec)
        public = _public_records(session, securities, today, as_of)
        linked = defaultdict(list)
        event_rows = session.execute(select(EventSecurity.security_id, Event, NewsItem, Document)
            .join(Event, Event.event_id == EventSecurity.event_id)
            .outerjoin(NewsItem, NewsItem.item_id == Event.item_id)
            .outerjoin(Document, Document.doc_id == Event.doc_id)
            .where(EventSecurity.security_id.in_(ids),
                   Event.published_at.between(as_of - timedelta(days=45), as_of), Event.created_at <= as_of,
                   or_(Event.country.is_(None), Event.country == code))
            .order_by(Event.published_at.desc(), Event.event_id))
        for key, event, news, document in event_rows:
            linked[key].append((event, news, document))

        for security in securities:
            setup = rows[security.security_id]
            fund = next((v for row in fundamentals[security.security_id]
                         if (v := _fundamental(row, security)) and
                         sum(key in v["metrics"] for key in BUSINESS_METRICS) >= 2), None)
            if not fund or not any(fund["metrics"].get(key, 0) > 0 for key in ("profit_margin", "roe", "fcf")):
                continue
            ownership = _ownership(security, holdings[security.symbol], pledge.get(security.symbol))
            news, ownership_events = [], []
            policy = public[security.security_id]
            seen_urls = {item["url"] for item in policy}
            for event, item, document in linked[security.security_id]:
                record = _event_card(event, item, document, security)
                if not record or record["url"] in seen_urls:
                    continue
                seen_urls.add(record["url"])
                if event.event_type in OWNERSHIP_EVENTS:
                    ownership_events.append(record)
                elif event.event_type in PUBLIC_EXPOSURE_EVENTS:
                    if record["status"] == "Public disclosure":
                        policy.append(record)
                else:
                    news.append(record)
            news.sort(key=lambda item: (item["status"] == "Public disclosure", item["date"]), reverse=True)
            why, outlook, risks = _case(fund["metrics"], setup, news[:3], ownership, policy)
            brief_pass = bool(briefing_symbol and briefing_symbol in (security.yf_symbol, security.symbol))
            output["candidates"].append({
                "security_id": security.security_id, "market": code, "symbol": security.symbol,
                "name": security.name, "exchange": security.exchange, "provider_symbol": security.yf_symbol,
                "score": setup["score"], "state": setup["state"], "scored_at": setup["as_of"],
                "price_date": setup["price_as_of"], "why": why, "outlook": outlook, "risks": risks,
                "fundamentals": fund, "news": news[:3], "ownership": ownership,
                "ownership_events": ownership_events[:3], "public_exposure": policy[:3],
                "filings_url": _filings_url(security),
                "briefing": {"snapshot_id": latest_brief.snapshot_id,
                             "p_outperform": _number(recommendation.get("p_outperform")),
                             "estimated_net_return": _number(recommendation.get("expected_net_return"))}
                if brief_pass else None,
            })

    output["candidates"].sort(key=lambda x: (
        not x["briefing"], -sum(bool(available) for available in (
            x["news"], x["ownership"] or x["ownership_events"])),
        -x["score"], x["symbol"],
    ))
    seen = set()
    unique = []
    for candidate in output["candidates"]:
        if candidate["symbol"] not in seen:
            unique.append(candidate)
            seen.add(candidate["symbol"])
    output["candidates"] = unique[:limit]
    return output
