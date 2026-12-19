"""Worker 20 — alert engine.

Turns events + scores into alerts. Rules are explicit and inspectable:
- material events (materiality >= threshold) on resolved securities
- new CONFIRMED_SETUP scores
- regime shifts (panic/bear transitions)
- prediction hits/misses at evaluation (via evaluate worker stats)

Delivery: alerts table always; optional ntfy.sh push when APEX_NTFY_URL set;
console log always. No paid services.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import requests
from sqlalchemy import select

from apex.config import SETTINGS
from apex.db import SessionLocal
from apex.logging import get_logger
from apex.models import (
    Alert,
    AlertSeverity,
    Event,
    EventSecurity,
    RegimeHistory,
    Security,
    SignalScore,
)
from apex.workers.base import Schedule, Worker

log = get_logger("apex.workers.alerts")

MATERIALITY_ALERT = 0.7
CONFIRMED_SCORE = 70.0


def _push_ntfy(title: str, body: str, priority: str = "default") -> None:
    url = SETTINGS.ntfy_url
    if not url:
        return
    try:
        requests.post(
            url,
            data=body.encode("utf-8"),
            headers={"Title": title[:200], "Priority": priority,
                     "Tags": "chart_with_upwards_trend"},
            timeout=10,
        )
    except Exception as exc:  # noqa: BLE001
        log.warning("ntfy_push_failed", error=str(exc)[:120])


def _push_telegram(title: str, body: str) -> None:
    """Telegram Bot API push — free, low-cost, spec §21."""
    token, chat = SETTINGS.telegram_bot_token, SETTINGS.telegram_chat_id
    if not token or not chat:
        return
    try:
        requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={
                "chat_id": chat,
                "text": f"*{title}*\n{body}"[:4000],
                "parse_mode": "Markdown",
                "disable_web_page_preview": True,
            },
            timeout=10,
        )
    except Exception as exc:  # noqa: BLE001
        log.warning("telegram_push_failed", error=str(exc)[:120])


def _notify(title: str, body: str, priority: str = "default") -> None:
    _push_ntfy(title, body, priority)
    _push_telegram(title, body)


class AlertWorker(Worker):
    name = "alert_engine"
    description = "Material events, setups, regime shifts -> alerts"
    schedule = Schedule(kind="interval", seconds=300)

    def run(self) -> None:
        created = 0
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        cutoff = now - timedelta(hours=2)
        dedupe_since = now - timedelta(hours=24)
        with SessionLocal() as s:
            existing_keys = {
                (a.kind, a.security_id, a.title)
                for a in s.execute(
                    select(Alert).where(Alert.created_at >= dedupe_since)
                ).scalars().all()
            }
            # 1) Material events on resolved securities
            evs = s.execute(
                select(Event, EventSecurity, Security)
                .join(EventSecurity, Event.event_id == EventSecurity.event_id)
                .join(Security, EventSecurity.security_id == Security.security_id)
                .where(Event.created_at >= cutoff)
                .where(Event.materiality >= MATERIALITY_ALERT)
            ).all()
            seen = set()
            for ev, es, sec in evs:
                key = (ev.event_id, sec.security_id)
                if key in seen:
                    continue
                seen.add(key)
                title = f"{sec.symbol}: {ev.headline[:200]}"
                akey = ("material_event", sec.security_id, title)
                if akey in existing_keys:
                    continue
                existing_keys.add(akey)
                sev = (AlertSeverity.CRITICAL if ev.materiality >= 0.85
                       else AlertSeverity.ACTION)
                s.add(Alert(
                    kind="material_event", severity=sev,
                    security_id=sec.security_id,
                    title=title,
                    payload={
                        "event_type": ev.event_type.value,
                        "materiality": ev.materiality,
                        "confidence": ev.confidence,
                        "direction": ev.direction,
                        "source_tier": ev.source_tier.value,
                    },
                ))
                created += 1
                _notify(
                    f"APEX {sec.symbol}: {ev.event_type.value}",
                    ev.headline[:400],
                    "high" if sev == AlertSeverity.CRITICAL else "default",
                )

            # 2) New confirmed setups
            scores = s.execute(
                select(SignalScore, Security)
                .join(Security, SignalScore.security_id == Security.security_id)
                .where(SignalScore.created_at >= cutoff)
                .where(SignalScore.opportunity_score >= CONFIRMED_SCORE)
            ).all()
            for sc, sec in scores:
                title = f"{sec.symbol}: setup score {sc.opportunity_score}"
                akey = ("confirmed_setup", sec.security_id, title)
                if akey in existing_keys:
                    continue
                existing_keys.add(akey)
                s.add(Alert(
                    kind="confirmed_setup", severity=AlertSeverity.WATCH,
                    security_id=sec.security_id,
                    title=title,
                    payload={
                        "score": sc.opportunity_score,
                        "state": sc.state.value,
                        "components": sc.components,
                        "entry_zone": (sc.evidence or {}).get("entry_zone"),
                        "invalidation": (sc.evidence or {}).get("invalidation"),
                    },
                ))
                created += 1

            # 2b) Public-disclosure insider clusters (key moments)
            try:
                from apex.intelligence.surveillance import scan_key_moments
                surv = scan_key_moments(days=7, limit=15)
                for cl in surv.get("insider_clusters", []):
                    title = f"{cl['symbol']} insider cluster ({cl['count']} filings): {cl['latest_headline'][:140]}"
                    akey = ("insider_cluster", cl["security_id"], title)
                    if akey in existing_keys:
                        continue
                    existing_keys.add(akey)
                    s.add(Alert(
                        kind="insider_cluster",
                        severity=AlertSeverity.ACTION,
                        security_id=cl["security_id"],
                        title=title[:300],
                        payload=cl,
                    ))
                    created += 1
            except Exception:  # noqa: BLE001
                pass

            s.commit()

        # 3) Regime shift detection (compare latest two records per market)
        try:
            with SessionLocal() as s:
                for mkt in ("IN", "US"):
                    rows = s.execute(
                        select(RegimeHistory)
                        .where(RegimeHistory.market == mkt)
                        .order_by(RegimeHistory.as_of.desc())
                        .limit(2)
                    ).scalars().all()
                    if len(rows) == 2 and rows[0].regime != rows[1].regime:
                        bad = rows[0].regime.value in {"bear", "panic"}
                        s.add(Alert(
                            kind="regime_shift",
                            severity=AlertSeverity.CRITICAL if bad else AlertSeverity.WATCH,
                            title=f"{mkt} regime: {rows[1].regime.value} -> {rows[0].regime.value}",
                            payload={"market": mkt,
                                     "from": rows[1].regime.value,
                                     "to": rows[0].regime.value},
                        ))
                        created += 1
                s.commit()
        except Exception as exc:  # noqa: BLE001
            self.logger.warning("regime_alert_failed", error=str(exc))

        self.checkpoint("last", {"created": created})
        self.logger.info("alerts_run", created=created)
