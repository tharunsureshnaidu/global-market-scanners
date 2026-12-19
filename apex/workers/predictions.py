"""Worker 18 — prediction worker.

Generates ledger predictions from the day's SignalScore rows. Baseline models
first (interpretable): a momentum-quality composite emits a probability that
the security beats its benchmark over the horizon. Complex models (logistic,
GBM) join only after the ledger proves incremental value — the spec's rule.

Prediction content (all point-in-time): features = score components + signal
snapshot; probability calibrated conservatively (shrunk toward 0.5).
"""

from __future__ import annotations

from datetime import date

from sqlalchemy import func, select

from apex.db import SessionLocal
from apex.logging import get_logger
from apex.models import ListingStatus, Prediction, Security, SignalScore
from apex.predictions.ledger import BASELINE, create_prediction, issuance_day
from apex.workers.base import Schedule, Worker

log = get_logger("apex.workers.predictions")

# Only predict on actionable states to keep the ledger meaningful.
PREDICT_STATES = {"SETUP_FORMING", "CONFIRMED_SETUP", "WATCH"}
MAX_PER_RUN = 200


class PredictionWorker(Worker):
    name = "prediction_engine"
    description = "Emit point-in-time predictions into the ledger"
    schedule = Schedule(kind="daily", at="16:45", tz="Asia/Kolkata")

    def run(self) -> None:
        today = date.today()
        created = 0
        with SessionLocal() as s:
            rank = func.row_number().over(
                partition_by=SignalScore.security_id,
                order_by=(SignalScore.created_at.desc(), SignalScore.score_id.desc()),
            ).label("recency")
            latest = select(SignalScore.score_id, rank).where(SignalScore.as_of == today).subquery()
            rows = s.execute(
                select(SignalScore, Security)
                .join(Security, SignalScore.security_id == Security.security_id)
                .join(latest, latest.c.score_id == SignalScore.score_id)
                .where(latest.c.recency == 1, Security.status == ListingStatus.ACTIVE)
                .where(SignalScore.state.in_(PREDICT_STATES))
                .order_by(SignalScore.opportunity_score.desc(), Security.security_id)
                .limit(MAX_PER_RUN)
            ).all()
            for hor, scale in (("5d", 0.05), ("20d", 0.10), ("60d", 0.18)):
                already_issued = {
                    sid for sid in s.execute(
                        select(Prediction.security_id).where(
                            Prediction.model_name == BASELINE,
                            Prediction.horizon == hor,
                            issuance_day() == today.isoformat(),
                        )
                    ).scalars().all()
                }
                for score, sec in rows:
                    if self.stop_requested:
                        break
                    if sec.security_id in already_issued:
                        continue
                    comp = score.opportunity_score or 50.0
                    raw_p = 0.5 + (comp - 50.0) / 100.0
                    prob = round(0.5 + (raw_p - 0.5) * 0.5, 4)
                    expected = round((comp - 50.0) / 100.0 * scale, 4)
                    sig = (score.evidence or {}).get("signal") or {}
                    create_prediction(
                        security_id=sec.security_id,
                        model_name=BASELINE,
                        horizon=hor,
                        features={
                            "opportunity_score": comp,
                            "components": score.components,
                            "missing_info": score.missing_info,
                            "price_as_of": sig.get("close"),
                            "benchmark": "^NSEI" if sec.country == "IN" else "SPY",
                        },
                        signal=sig,
                        regime=score.regime,
                        expected_return=expected,
                        probability=prob,
                        uncertainty=round(abs(prob - 0.5) * 2, 4),
                        entry_assumptions=(score.evidence or {}).get("entry_zone"),
                        invalidation=(score.evidence or {}).get("invalidation"),
                        model_version="baseline_v1",
                        as_of=today,
                    )
                    created += 1
        self.checkpoint("last", {"created": created, "as_of": str(today)})
        self.logger.info("predictions_created", count=created)
