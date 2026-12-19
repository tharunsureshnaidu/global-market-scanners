"""APEX worker framework.

Every worker is a long-running or scheduled unit with:
- independent startup/shutdown and graceful termination (SIGINT/SIGTERM)
- heartbeats recorded in ``worker_heartbeats``
- persistent checkpoints in ``job_checkpoints`` (idempotent re-runs)
- configurable retry with exponential backoff
- structured logs and failure records in ``worker_failures``

Workers declare a ``schedule`` and are driven by ``apex.scheduler``; they can
also be run standalone via ``python -m apex worker <name> --once``.
"""

from __future__ import annotations

import os
import signal
import threading
import time
import traceback
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import select

from apex.config import SETTINGS
from apex.db import SessionLocal
from apex.logging import get_logger
from apex.models import JobCheckpoint, WorkerFailure, WorkerHeartbeat, WorkerStatus

log = get_logger("apex.workers")


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class Schedule:
    """Declarative run schedule for a worker.

    kind:
      - "interval": every ``seconds``
      - "daily": once per day at ``at`` "HH:MM" in ``tz`` (market timezone)
      - "market_close": once per trading day shortly after ``at`` in market tz
      - "market_open": once per trading day shortly after open
      - "weekly": once per week on ``weekday`` (0=Mon) at ``at``
      - "manual": only via CLI / event trigger
    """

    def __init__(
        self,
        kind: str = "interval",
        seconds: int = 3600,
        at: str = "16:30",
        tz: str = "Asia/Kolkata",
        weekday: int = 0,
        market: str | None = None,
    ) -> None:
        self.kind = kind
        self.seconds = seconds
        self.at = at
        self.tz = tz
        self.weekday = weekday
        self.market = market  # "IN" | "US" for calendar-aware schedules

    def __repr__(self) -> str:  # pragma: no cover - debug aid
        return (
            f"Schedule({self.kind}, seconds={self.seconds}, at={self.at}, "
            f"tz={self.tz}, weekday={self.weekday}, market={self.market})"
        )


def try_lock_file(handle) -> bool:
    """Acquire a process lock until the open file handle closes."""
    try:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


class Worker(ABC):
    """Base class for all APEX workers."""

    name: str = "worker"
    description: str = ""
    schedule: Schedule = Schedule(kind="manual")
    # Max consecutive failures before the scheduler backs off exponentially.
    max_retries: int = 3
    retry_base_seconds: int = 60

    def __init__(self) -> None:
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.logger = get_logger(f"apex.worker.{self.name}")

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run_loop, name=f"apex-{self.name}", daemon=True
        )
        self._thread.start()
        self.logger.info("worker_started", worker=self.name)

    def stop(self, timeout: float = 30.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
        self.logger.info("worker_stopped", worker=self.name)

    @property
    def stop_requested(self) -> bool:
        return self._stop.is_set()

    def _run_loop(self) -> None:
        failures = 0
        while not self._stop.is_set():
            try:
                self.run_once()
                failures = 0
            except Exception as exc:  # noqa: BLE001 - worker isolation boundary
                failures += 1
                backoff = min(
                    self.retry_base_seconds * (2 ** (failures - 1)), 3600
                )
                self.logger.error(
                    "worker_failed",
                    worker=self.name,
                    error=str(exc),
                    failures=failures,
                    backoff_seconds=backoff,
                    exc_info=True,
                )
                self._stop.wait(backoff)
                continue
            # Idle sleep; scheduler-driven workers are invoked via run_once
            # by the scheduler, standalone mode sleeps between manual runs.
            self._stop.wait(self._idle_seconds())

    def _idle_seconds(self) -> float:
        return 3600.0

    # -- worker contract ----------------------------------------------------

    @abstractmethod
    def run(self) -> None:
        """Do one unit of work. Must be idempotent and checkpointed."""

    # -- ops helpers ---------------------------------------------------------

    def run_once(self) -> None:
        """Single execution used by the scheduler and ``worker --once``."""
        run_dir = SETTINGS.data_dir / "run" / "workers"
        run_dir.mkdir(parents=True, exist_ok=True)
        with (run_dir / f"{self.name}.lock").open("a+") as lock:
            if not try_lock_file(lock):
                self.logger.info("worker_already_running", worker=self.name)
                return
            self._beat(WorkerStatus.RUNNING)
            try:
                self.run()
                self._beat(WorkerStatus.IDLE, success=True)
            except Exception as exc:  # noqa: BLE001
                self._record_failure(exc)
                self._beat(WorkerStatus.ERROR, error=str(exc)[:500])
                raise

    def checkpoint(self, key: str, state: dict[str, Any]) -> None:
        with SessionLocal() as s:
            row = s.execute(
                select(JobCheckpoint).where(
                    JobCheckpoint.worker == self.name,
                    JobCheckpoint.key == key,
                )
            ).scalar_one_or_none()
            if row is None:
                row = JobCheckpoint(worker=self.name, key=key, state=state)
                s.add(row)
            else:
                row.state = state
            s.commit()

    def get_checkpoint(self, key: str) -> dict[str, Any] | None:
        with SessionLocal() as s:
            row = s.execute(
                select(JobCheckpoint).where(
                    JobCheckpoint.worker == self.name,
                    JobCheckpoint.key == key,
                )
            ).scalar_one_or_none()
            return dict(row.state) if row else None

    def _beat(self, status: WorkerStatus, *, success: bool = False,
              error: str | None = None) -> None:
        with SessionLocal() as s:
            row = s.get(WorkerHeartbeat, self.name)
            if row is None:
                row = WorkerHeartbeat(worker=self.name)
                s.add(row)
            row.status = status
            row.last_run_at = _utcnow()
            if success:
                row.last_success_at = _utcnow()
                row.run_count = (row.run_count or 0) + 1
                row.last_error = None
            if error:
                row.last_error = error
            s.commit()

    def _record_failure(self, exc: BaseException) -> None:
        try:
            with SessionLocal() as s:
                s.add(
                    WorkerFailure(
                        worker=self.name,
                        error=f"{type(exc).__name__}: {exc}\n"
                        f"{traceback.format_exc(limit=5)}",
                    )
                )
                s.commit()
        except Exception:  # noqa: BLE001 - never let failure recording crash
            pass

    # -- scheduling -----------------------------------------------------------

    def due(self, now: datetime | None = None) -> bool:
        """Whether the scheduler should invoke this worker now (UTC)."""
        return schedule_due(self.schedule, now)


def schedule_due(schedule: Schedule, now: datetime | None = None) -> bool:
    """Pure function: is a Schedule due at ``now`` (UTC)?"""
    import zoneinfo

    now = now or _utcnow()
    if schedule.kind == "manual":
        return False
    if schedule.kind == "interval":
        # Interval schedules are driven by the scheduler's tick; due() returns
        # True every call and the scheduler rate-limits via last_run_at.
        return True
    tz = zoneinfo.ZoneInfo(schedule.tz)
    local = now.replace(tzinfo=timezone.utc).astimezone(tz)
    hh, mm = (int(x) for x in schedule.at.split(":"))
    target = local.replace(hour=hh, minute=mm, second=0, microsecond=0)
    if schedule.kind in {"daily", "weekly", "market_open", "market_close"}:
        # Clock gate only — the scheduler dedupes "already ran today/this week"
        # via the worker heartbeat's last_run_at.
        if schedule.kind == "weekly" and local.weekday() != schedule.weekday:
            return False
        return local.time() >= target.time()
    return False


def install_signal_handlers(stop_events: list[threading.Event]) -> None:
    """Wire SIGINT/SIGTERM to set every worker stop event."""

    def _handler(signum, _frame):  # noqa: ANN001
        for ev in stop_events:
            ev.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _handler)
        except (ValueError, OSError):  # not main thread / unsupported
            pass
