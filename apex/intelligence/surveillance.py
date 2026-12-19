"""Public-disclosure market surveillance & key-moment anomaly detection.

Strictly uses public regulatory filings (SEBI PIT Reg-7, SAST Reg-29,
NSE bulk/block deals, SHP pledges, SEC Form 4/8-K) and public price/volume
data to flag unusual clusters and volume-catalyst moments for research.
Never collects or infers non-public MNPI.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import desc, select

from apex.db import SessionLocal
from apex.ml import pit_store
from apex.models import Event, EventSecurity, EventType, ListingStatus, Security

INSIDER_TYPES = (
    EventType.PROMOTER_BUY,
    EventType.PROMOTER_SELL,
    EventType.INSIDER_BUY,
    EventType.INSIDER_SELL,
    EventType.SHARE_PLEDGE,
    EventType.PLEDGE_REDUCTION,
    EventType.BULK_DEAL,
    EventType.BLOCK_DEAL,
)


def scan_key_moments(
    market: str | None = None,
    *,
    days: int = 14,
    min_rvol: float = 2.2,
    min_abs_ret_1d: float = 0.035,
    limit: int = 30,
) -> dict[str, Any]:
    """Detect clustered insider/promoter filings and unusual volume-catalyst spikes."""
    mkts = [market.upper()] if market else ["IN", "US"]
    cutoff = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=days)

    with SessionLocal() as s:
        rows = s.execute(
            select(Event, EventSecurity, Security)
            .join(EventSecurity, Event.event_id == EventSecurity.event_id)
            .join(Security, EventSecurity.security_id == Security.security_id)
            .where(
                Security.country.in_(mkts),
                Security.status == ListingStatus.ACTIVE,
                Event.event_type.in_(INSIDER_TYPES),
                Event.created_at >= cutoff,
            )
            .order_by(desc(Event.materiality), desc(Event.created_at))
            .limit(400)
        ).all()

        recent_cat = s.execute(
            select(Event, EventSecurity, Security)
            .join(EventSecurity, Event.event_id == EventSecurity.event_id)
            .join(Security, EventSecurity.security_id == Security.security_id)
            .where(
                Security.country.in_(mkts),
                Security.status == ListingStatus.ACTIVE,
                Event.materiality >= 0.45,
                Event.created_at >= cutoff,
            )
            .order_by(desc(Event.created_at))
            .limit(400)
        ).all()

    # 1. Clustered & high-materiality insider/promoter/deal filings
    by_sec: dict[str, dict[str, Any]] = {}
    for ev, _, sec in rows:
        entry = by_sec.setdefault(sec.security_id, {
            "security_id": sec.security_id,
            "symbol": sec.symbol,
            "market": sec.country,
            "count": 0,
            "buy_count": 0,
            "sell_count": 0,
            "max_materiality": 0.0,
            "types": set(),
            "latest_headline": ev.headline,
            "latest_at": ev.created_at.isoformat() if ev.created_at else None,
        })
        entry["count"] += 1
        if ev.event_type in (EventType.PROMOTER_BUY, EventType.INSIDER_BUY, EventType.PLEDGE_REDUCTION):
            entry["buy_count"] += 1
        elif ev.event_type in (EventType.PROMOTER_SELL, EventType.INSIDER_SELL, EventType.SHARE_PLEDGE):
            entry["sell_count"] += 1
        entry["max_materiality"] = max(entry["max_materiality"], float(ev.materiality or 0.0))
        entry["types"].add(ev.event_type.value)

    insider_clusters: list[dict[str, Any]] = []
    for entry in by_sec.values():
        if entry["count"] >= 2 or entry["max_materiality"] >= 0.7:
            insider_clusters.append({
                **{k: v for k, v in entry.items() if k != "types"},
                "types": sorted(entry["types"]),
            })
    insider_clusters.sort(key=lambda x: (x["count"], x["max_materiality"]), reverse=True)

    # 2. Unusual volume + price move spikes ("key moments") cross-checked with filings
    cat_by_sym: dict[tuple[str, str], list[str]] = {}
    for ev, _, sec in recent_cat:
        cat_by_sym.setdefault((sec.country, sec.symbol.upper()), []).append(
            f"[{ev.event_type.value}] {ev.headline[:100]}"
        )

    volume_spikes: list[dict[str, Any]] = []
    for mkt in mkts:
        fp = pit_store.panel_path(mkt)
        if not fp.exists():
            continue
        df = pit_store.query_latest_features(mkt)
        if df.empty:
            continue
        spikes = df[
            (df["rvol_20d"] >= min_rvol)
            & (df["ret_1d"].abs() >= min_abs_ret_1d)
            & (df["dollar_vol_20d"] >= (500_000 if mkt == "IN" else 250_000))
        ].copy()
        if spikes.empty:
            continue
        spikes["spike_score"] = spikes["rvol_20d"] * spikes["ret_1d"].abs() * 100.0
        for _, r in spikes.sort_values("spike_score", ascending=False).head(limit).iterrows():
            sym = str(r["symbol"]).upper()
            cats = cat_by_sym.get((mkt, sym), [])
            volume_spikes.append({
                "symbol": sym,
                "market": mkt,
                "date": str(r["date"]),
                "close": round(float(r["close"]), 2),
                "ret_1d_pct": round(float(r["ret_1d"]) * 100.0, 2),
                "rvol_20d": round(float(r["rvol_20d"]), 2),
                "ret_20d_pct": round(float(r["ret_20d"]) * 100.0, 2) if r["ret_20d"] == r["ret_20d"] else None,
                "linked_catalysts": cats[:3],
                "has_disclosure": bool(cats),
            })

    volume_spikes.sort(key=lambda x: (x["has_disclosure"], x["rvol_20d"] * abs(x["ret_1d_pct"])), reverse=True)
    return {
        "window_days": days,
        "markets": mkts,
        "insider_clusters": insider_clusters[:limit],
        "volume_key_moments": volume_spikes[:limit],
        "note": "Public regulatory disclosures & market volume/price anomalies only",
    }


__all__ = ["scan_key_moments"]
