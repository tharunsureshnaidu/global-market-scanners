"""Morning briefing worker — the daily product (§9).

Runs the unified decision engine and the qualification gates once per
trading morning per market, persisting an immutable briefing snapshot
(pick or NO_RECOMMENDATION). Heavy path: full decide() retrain — kept
to once-daily market_open schedules, never interval-driven.
"""
from __future__ import annotations

import os
import threading

from apex.workers.base import Schedule, Worker

_BRIEFING_LOCK = threading.Lock()


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _env_models() -> list[str]:
    raw = os.environ.get("APEX_BRIEFING_MODELS", "").strip()
    if raw:
        return [m.strip() for m in raw.split(",") if m.strip()]
    # Four distinct inductive-bias families (linear, hist GBDT, LightGBM, RF);
    # keeps autonomous CPU briefings ~1-2 min while xgb/catboost remain opt-in.
    return ["logistic_reg", "hgb_clf", "lgbm_clf", "rf_clf"]


class MorningBriefingWorker(Worker):
    """One market's daily briefing. ``market`` is set by subclass."""

    market = "IN"
    horizon = "20d"
    name = "morning_briefing_in"
    description = ("Daily UP/DOWN decision + qualification gates -> "
                   "one pick or NO_RECOMMENDATION")
    schedule = Schedule(kind="market_open", at="09:20",
                        tz="Asia/Kolkata", market="IN")

    def run(self) -> None:
        from sqlalchemy import desc, select

        from apex.db import SessionLocal
        from apex.models import Security, SignalScore, WatchlistItem
        from apex.research import briefing, verdict as verdict_mod

        with _BRIEFING_LOCK:
            cfg = briefing.BriefingConfig(horizon=self.horizon)
            out = briefing.run_morning(
                self.market,
                horizon=self.horizon,
                models=_env_models(),
                limit=_env_int("APEX_BRIEFING_LIMIT", 20),
                n_splits=_env_int("APEX_BRIEFING_SPLITS", 2),
                persist=True,
                cfg=cfg,
            )
        if out.get("error"):
            raise RuntimeError(str(out["error"]))
        verdict = out.get("verdict", "unknown")
        self.logger.info(
            "briefing_done",
            market=self.market,
            verdict=verdict,
            screened=out.get("screened"),
            n_qualified=out.get("n_qualified"),
        )
        # Keep collective verdicts fresh for watched/top-scored symbols.
        try:
            with SessionLocal() as s:
                syms = [
                    r.symbol
                    for r in s.execute(
                        select(Security)
                        .join(WatchlistItem, WatchlistItem.security_id == Security.security_id)
                        .where(Security.country == self.market)
                        .limit(5)
                    ).scalars().all()
                ]
                if len(syms) < 5:
                    for _, sec in s.execute(
                        select(SignalScore, Security)
                        .join(Security, SignalScore.security_id == Security.security_id)
                        .where(Security.country == self.market)
                        .order_by(desc(SignalScore.opportunity_score))
                        .limit(5)
                    ).all():
                        if sec.symbol not in syms:
                            syms.append(sec.symbol)
            for sym in syms[:5]:
                if self.stop_requested:
                    break
                try:
                    verdict_mod.assess_security(
                        sym, self.market, horizon="swing", persist=True
                    )
                except Exception:  # noqa: BLE001
                    pass
        except Exception:  # noqa: BLE001
            pass


class USMorningBriefingWorker(MorningBriefingWorker):
    market = "US"
    name = "morning_briefing_us"
    schedule = Schedule(kind="market_open", at="09:35",
                        tz="America/New_York", market="US")


__all__ = ["MorningBriefingWorker", "USMorningBriefingWorker"]
