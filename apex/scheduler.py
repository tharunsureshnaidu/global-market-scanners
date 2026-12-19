"""APEX scheduler — drives registered workers on their declared schedules.

Tick loop (default 60s). For each worker:
- ``interval``: run when ``seconds`` elapsed since last success (or shorter retry
  backoff on error when no recent success exists).
- ``daily``/``weekly``/``market_*``: clock gate + dedupe via heartbeat
  ``last_run_at`` (local date / ISO week) + exchange-calendar check for
  market-aware kinds (uses ``market_holidays`` from the parent repo).
- ``manual``: never auto-run.

Workers run in-process threads bounded by a concurrency semaphore (default 4)
so cold-start bursts do not stampede SQLite or rate-limited APIs; a worker that
is already running is skipped (no overlapping runs of the same worker).
"""

from __future__ import annotations

import os
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import IO

from sqlalchemy import func, select

from apex.logging import get_logger
from apex.models import Security, WorkerHeartbeat, WorkerStatus
from apex.workers.base import Schedule, Worker, try_lock_file

log = get_logger("apex.scheduler")

try:  # parent-repo trading calendar
    from market_holidays import is_trading_day  # type: ignore
except Exception:  # pragma: no cover - calendar optional
    def is_trading_day(market: str, d) -> bool:  # type: ignore
        return True

# Priority execution order on startup/ticks: ingestion -> enrichment -> analysis -> output
_PRIORITY_ORDER = [
    "security_universe",
    "market_data_in",
    "market_data_us",
    "rss_collection",
    "filings_in",
    "filings_us",
    "gdelt_news",
    "ir_pages",
    "ownership_in",
    "govt_tenders",
    "ollama_extraction",
    "entity_resolution",
    "fundamental_analysis",
    "technical_analysis",
    "volume_liquidity",
    "derivatives_analysis",
    "sector_macro",
    "cross_market_intel",
    "opportunity_scoring",
    "signal_synthesis",
    "event_stats",
    "prediction_engine",
    "backtest_evaluation",
    "morning_briefing_in",
    "morning_briefing_us",
    "alert_engine",
    "health_data_quality",
    "browser_collection",
    "company_documents",
]
_PRIORITY_RANK = {name: i for i, name in enumerate(_PRIORITY_ORDER)}

_ERROR_RETRY_SECONDS = 300


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _tz(name: str):
    import zoneinfo

    return zoneinfo.ZoneInfo(name)


def _local_now(tz: str) -> datetime:
    return _utcnow().replace(tzinfo=timezone.utc).astimezone(_tz(tz))


def _already_ran_today(hb: WorkerHeartbeat | None, schedule: Schedule) -> bool:
    if hb is None or hb.last_run_at is None:
        return False
    local_last = hb.last_run_at.replace(tzinfo=timezone.utc).astimezone(
        _tz(schedule.tz)
    )
    local_now = _local_now(schedule.tz)
    if schedule.kind == "weekly":
        return local_last.isocalendar()[:2] == local_now.isocalendar()[:2]
    return local_last.date() == local_now.date()


def _market_open_today(schedule: Schedule) -> bool:
    """Exchange-calendar gate for market_open/market_close kinds."""
    if not schedule.market:
        return True
    return is_trading_day(schedule.market, _local_now(schedule.tz).date())


# -- Single-scheduler lock ---------------------------------------------------

_LOCK_HANDLE: IO[str] | None = None
_LOCK_MUTEX = threading.Lock()


def acquire_scheduler_lock() -> bool:
    """Acquire an exclusive non-blocking process lock for the scheduler."""
    global _LOCK_HANDLE
    from apex.config import SETTINGS

    with _LOCK_MUTEX:
        if _LOCK_HANDLE is not None:
            return True
        run_dir = SETTINGS.data_dir / "run"
        run_dir.mkdir(parents=True, exist_ok=True)
        lock_path = run_dir / "scheduler.lock"
        fh = open(lock_path, "a+", encoding="utf-8")
        if not try_lock_file(fh):
            fh.close()
            return False
        fh.seek(0)
        fh.truncate()
        fh.write(f"{os.getpid()}\n")
        fh.flush()
        _LOCK_HANDLE = fh
        return True


def release_scheduler_lock() -> None:
    """Release the scheduler process lock if held by this process."""
    global _LOCK_HANDLE
    with _LOCK_MUTEX:
        if _LOCK_HANDLE is None:
            return
        try:
            if os.name == "nt":
                import msvcrt

                _LOCK_HANDLE.seek(0)
                msvcrt.locking(_LOCK_HANDLE.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(_LOCK_HANDLE.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        try:
            _LOCK_HANDLE.close()
        except OSError:
            pass
        _LOCK_HANDLE = None


def scheduler_lock_pid() -> int | None:
    """Return PID in scheduler.lock if an external scheduler appears active."""
    from apex.config import SETTINGS

    lock_path = SETTINGS.data_dir / "run" / "scheduler.lock"
    if not lock_path.exists():
        return None
    try:
        with lock_path.open("a+", encoding="utf-8") as fh:
            if try_lock_file(fh):
                return None
            fh.seek(0)
            raw = fh.read().strip()
            return int(raw) if raw else None
    except (OSError, ValueError):
        return None


class Scheduler:
    def __init__(
        self,
        workers: list[Worker],
        tick_seconds: int = 60,
        max_concurrent: int = 6,
    ) -> None:
        ordered = sorted(
            workers, key=lambda w: (_PRIORITY_RANK.get(w.name, 999), w.name)
        )
        self.workers = {w.name: w for w in ordered}
        self.tick_seconds = tick_seconds
        self.max_concurrent = max(1, int(max_concurrent))
        self._sem = threading.Semaphore(self.max_concurrent)
        self._running: set[str] = set()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.started_at: datetime | None = None
        self.last_tick_at: datetime | None = None

    def run_forever(self) -> None:
        self.started_at = _utcnow()
        _clear_stale_running_heartbeats()
        log.info(
            "scheduler_started",
            workers=list(self.workers),
            tick=self.tick_seconds,
            max_concurrent=self.max_concurrent,
        )
        while not self._stop.is_set():
            try:
                self.tick()
            except Exception as exc:  # noqa: BLE001
                log.error("scheduler_tick_error", error=str(exc), exc_info=True)
            self._stop.wait(self.tick_seconds)

    def stop(self) -> None:
        self._stop.set()
        for w in self.workers.values():
            w.stop()

    def status_snapshot(self) -> dict:
        with self._lock:
            running = sorted(self._running)
        return {
            "running": not self._stop.is_set() and self.started_at is not None,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "last_tick_at": (
                self.last_tick_at.isoformat() if self.last_tick_at else None
            ),
            "active_workers": running,
            "registered_workers": len(self.workers),
            "tick_seconds": self.tick_seconds,
        }

    def tick(self) -> list[str]:
        """One scheduling pass; returns names of workers invoked."""
        invoked: list[str] = []
        now = _utcnow()
        self.last_tick_at = now
        for name, worker in self.workers.items():
            if self._stop.is_set():
                break
            sched = worker.schedule
            if sched.kind == "manual":
                continue
            with self._lock:
                if name in self._running:
                    continue
            if sched.kind == "interval":
                if not self._interval_due(worker, now):
                    continue
            else:
                if not self._calendar_due(worker, now):
                    continue
            self._invoke(worker)
            invoked.append(name)
        return invoked

    # -- due checks ---------------------------------------------------------

    def _interval_due(self, worker: Worker, now: datetime) -> bool:
        sched: Schedule = worker.schedule
        with SessionLocal_read() as s:
            hb = s.get(WorkerHeartbeat, worker.name)
            if hb is None:
                return True
            if hb.status == WorkerStatus.ERROR:
                last_try = hb.last_run_at or hb.last_success_at
                if last_try is None:
                    return True
                retry_wait = min(sched.seconds, _ERROR_RETRY_SECONDS)
                return now - last_try >= timedelta(seconds=retry_wait)
            last = hb.last_success_at
        if last is None:
            return True
        return now - last >= timedelta(seconds=sched.seconds)

    def _calendar_due(self, worker: Worker, now: datetime) -> bool:
        sched: Schedule = worker.schedule
        # Cold-start: if universe is completely empty, run security_universe now.
        if worker.name == "security_universe" and _universe_empty():
            return not _already_ran(worker, sched)
        # Cold-start: populate initial morning briefing/decisions once prices exist.
        if worker.name in {"morning_briefing_in", "morning_briefing_us"}:
            mkt = "IN" if worker.name.endswith("_in") else "US"
            if _needs_initial_briefing(mkt) and not _succeeded_today(worker, sched):
                return True

        local = now.replace(tzinfo=timezone.utc).astimezone(_tz(sched.tz))
        hh, mm = (int(x) for x in sched.at.split(":"))
        if (local.hour, local.minute) < (hh, mm):
            return False
        if sched.kind in {"market_open", "market_close"} and not _market_open_today(
            sched
        ):
            return False
        if _already_ran(worker, sched):
            return False
        return True

    def _invoke(self, worker: Worker) -> None:
        def _target() -> None:
            acquired = False
            try:
                while not self._stop.is_set():
                    if self._sem.acquire(timeout=1.0):
                        acquired = True
                        break
                if not acquired or self._stop.is_set():
                    return
                worker.run_once()
            except Exception:  # noqa: BLE001 - already recorded by run_once
                pass
            finally:
                if acquired:
                    self._sem.release()
                with self._lock:
                    self._running.discard(worker.name)

        with self._lock:
            self._running.add(worker.name)
        threading.Thread(
            target=_target, name=f"run-{worker.name}", daemon=True
        ).start()


def _clear_stale_running_heartbeats() -> None:
    try:
        with SessionLocal_read() as s:
            rows = s.execute(
                select(WorkerHeartbeat).where(
                    WorkerHeartbeat.status == WorkerStatus.RUNNING
                )
            ).scalars().all()
            if rows:
                for row in rows:
                    row.status = WorkerStatus.IDLE
                s.commit()
    except Exception:  # noqa: BLE001
        pass


def _needs_initial_briefing(market: str) -> bool:
    try:
        from apex.analysis import prices as price_store
        from apex.models import RecommendationSnapshot

        if len(price_store.stored_symbols(market)) < 5:
            return False
        with SessionLocal_read() as s:
            cnt = s.execute(
                select(func.count(RecommendationSnapshot.snapshot_id)).where(
                    RecommendationSnapshot.market == market,
                    RecommendationSnapshot.task == "morning_briefing",
                )
            ).scalar() or 0
            return cnt == 0
    except Exception:  # noqa: BLE001
        return False


def _universe_empty() -> bool:
    try:
        with SessionLocal_read() as s:
            cnt = s.execute(select(func.count(Security.security_id))).scalar() or 0
            return cnt == 0
    except Exception:  # noqa: BLE001
        return False


def _succeeded_today(worker: Worker, sched: Schedule) -> bool:
    from apex.db import SessionLocal

    with SessionLocal() as s:
        hb = s.get(WorkerHeartbeat, worker.name)
    if hb is None or hb.last_success_at is None:
        return False
    local_last = hb.last_success_at.replace(tzinfo=timezone.utc).astimezone(
        _tz(sched.tz)
    )
    local_now = _local_now(sched.tz)
    return local_last.date() == local_now.date()


def _already_ran(worker: Worker, sched: Schedule) -> bool:
    from apex.db import SessionLocal

    with SessionLocal() as s:
        hb = s.get(WorkerHeartbeat, worker.name)
    return _already_ran_today(hb, sched)


# read-only session helper kept separate so tick() stays simple
def SessionLocal_read():  # noqa: N802 - mirrors SessionLocal usage
    from apex.db import SessionLocal

    return SessionLocal()


def build_default_workers() -> list[Worker]:
    """Instantiate every registered worker with its declared schedule."""
    from apex.workers.registry import WORKERS

    workers = [cls() for cls in WORKERS.values()]
    return sorted(workers, key=lambda w: (_PRIORITY_RANK.get(w.name, 999), w.name))


def main() -> None:
    from apex.config import SETTINGS
    from apex.db import init_db
    from apex.logging import configure_logging

    configure_logging()
    init_db()
    if not acquire_scheduler_lock():
        log.warning(
            "scheduler_already_running",
            pid=scheduler_lock_pid(),
        )
        return
    workers = build_default_workers()
    sched = Scheduler(workers, tick_seconds=SETTINGS.worker_tick_seconds)
    try:
        sched.run_forever()
    except KeyboardInterrupt:
        sched.stop()
    finally:
        release_scheduler_lock()


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
