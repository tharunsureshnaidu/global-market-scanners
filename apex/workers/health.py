"""Worker 21 — health & data-quality monitor.

Reports worker heartbeats, stale data, failure records, and feed freshness.
Exposes a ``health_report()`` used by the API /health endpoint and a daily
summary alert when things degrade.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from sqlalchemy import func, select

from apex.db import SessionLocal
from apex.logging import get_logger
from apex.models import (
    Alert,
    AlertSeverity,
    NewsItem,
    WorkerFailure,
    WorkerHeartbeat,
)
from apex.workers.base import Schedule, Worker

log = get_logger("apex.workers.health")

STALE_AFTER = timedelta(hours=26)


def _system_metrics() -> dict:
    """CPU/RAM/disk snapshot for the laptop resource budget (spec §22)."""
    try:
        import psutil

        vm = psutil.virtual_memory()
        sw = psutil.swap_memory()
        disk = psutil.disk_usage(".")
        return {
            "cpu_percent": psutil.cpu_percent(interval=0.2),
            "ram_used_gb": round(vm.used / 1e9, 1),
            "ram_total_gb": round(vm.total / 1e9, 1),
            "ram_percent": vm.percent,
            "swap_percent": sw.percent,
            "disk_used_gb": round(disk.used / 1e9, 1),
            "disk_total_gb": round(disk.total / 1e9, 1),
            "disk_percent": disk.percent,
        }
    except Exception:  # noqa: BLE001
        return {}


def health_report() -> dict:
    """Full health snapshot for API/CLI."""
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    from apex.workers.registry import WORKERS
    with SessionLocal() as s:
        beats = s.execute(select(WorkerHeartbeat)).scalars().all()
        workers = []
        for b in beats:
            last = b.last_run_at
            cls = WORKERS.get(b.worker)
            kind = getattr(getattr(cls, "schedule", None), "kind", "interval")
            limit = timedelta(days=8) if kind == "weekly" else STALE_AFTER
            stale = last is None or (now - last) > limit
            workers.append({
                "worker": b.worker,
                "status": b.status.value,
                "last_run_at": last.isoformat() if last else None,
                "last_success_at": b.last_success_at.isoformat()
                if b.last_success_at else None,
                "run_count": b.run_count,
                "last_error": (b.last_error or "")[:200] or None,
                "stale": stale,
            })
        # unresolved failures in last 24h
        day_ago = now - timedelta(hours=24)
        fails = s.execute(
            select(func.count()).select_from(WorkerFailure)
            .where(WorkerFailure.failed_at >= day_ago)
            .where(WorkerFailure.resolved == False)  # noqa: E712
        ).scalar() or 0
        # news freshness
        latest_news = s.execute(
            select(func.max(NewsItem.retrieved_at))
        ).scalar()
        unprocessed = s.execute(
            select(func.count()).select_from(NewsItem)
            .where(NewsItem.processed == False)  # noqa: E712
        ).scalar() or 0
        open_alerts = s.execute(
            select(func.count()).select_from(Alert)
            .where(Alert.acknowledged == False)  # noqa: E712
        ).scalar() or 0
    return {
        "generated_at": now.isoformat(),
        "system": _system_metrics(),
        "workers": workers,
        "unresolved_failures_24h": fails,
        "latest_news_at": latest_news.isoformat() if latest_news else None,
        "unprocessed_news": unprocessed,
        "open_alerts": open_alerts,
        "ok": fails == 0 and all(not w["stale"] for w in workers),
    }


class HealthWorker(Worker):
    name = "health_data_quality"
    description = "Worker heartbeats, freshness, failure tracking"
    schedule = Schedule(kind="interval", seconds=1800)

    def run(self) -> None:
        report = health_report()
        stale = [w["worker"] for w in report["workers"] if w["stale"]]
        fails = report["unresolved_failures_24h"]
        sysm = report.get("system") or {}
        pressure = (sysm.get("ram_percent") or 0) > 90 or (sysm.get("disk_percent") or 0) > 90
        self.checkpoint("last", {
            "ok": report["ok"], "stale_workers": stale,
            "failures_24h": fails, "open_alerts": report["open_alerts"],
            "system": sysm, "resource_pressure": pressure,
        })
        if stale or fails > 5 or pressure:
            with SessionLocal() as s:
                s.add(Alert(
                    kind="system_health", severity=AlertSeverity.WATCH,
                    title=f"APEX health: {len(stale)} stale workers, "
                          f"{fails} failures/24h"
                          + (" — RESOURCE PRESSURE" if pressure else ""),
                    payload={"stale": stale, "failures": fails,
                             "system": sysm},
                ))
                s.commit()
        self.logger.info("health_run", ok=report["ok"], stale=stale,
                         failures=fails)
