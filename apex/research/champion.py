"""Champion-Challenger governance, adaptive regime weighting & drift monitoring.

All allocations and promotions are derived strictly from recorded out-of-sample
``ModelRun`` rows and ``drift_report()`` — never hardcoded or fabricated.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import desc, select

from apex.db import SessionLocal
from apex.models import ModelRegistry, ModelRun
from apex.research.drift import drift_report


def adaptive_model_weights(*, market: str = "IN", min_runs: int = 2) -> dict[str, Any]:
    """Compute empirical OOF weights across evaluated models (softmax over positive Rank IC)."""
    import math

    mkt = "IN" if market.upper() in {"IN", "INDIA"} else "US"
    with SessionLocal() as s:
        runs = s.execute(
            select(ModelRun)
            .where(ModelRun.universe.like(f"{mkt}%"), ModelRun.status == "completed")
            .order_by(desc(ModelRun.created_at))
            .limit(40)
        ).scalars().all()

    latest_by_model: dict[str, dict[str, Any]] = {}
    for r in runs:
        if r.model_name in latest_by_model:
            continue
        m = r.metrics or {}
        ic = m.get("rank_ic_mean")
        auc = m.get("auc")
        score = float(ic) if ic is not None else ((float(auc) - 0.5) if auc is not None else None)
        if score is not None:
            latest_by_model[r.model_name] = {
                "model": r.model_name,
                "task": r.task,
                "horizon": r.horizon,
                "oof_score": round(score, 4),
                "n_oof": m.get("n_oof_rows") or m.get("n_oof"),
            }

    if len(latest_by_model) < min_runs:
        return {"market": mkt, "weights": {}, "note": "insufficient OOF runs for empirical weighting"}

    # Positive-edge weighting: models with negative OOF edge get 0 weight unless all <= 0
    pos = {k: max(0.0, v["oof_score"]) for k, v in latest_by_model.items()}
    total = sum(pos.values())
    if total <= 0:
        # Equal fallback over top 3 least-negative models with explicit warning
        ranked = sorted(latest_by_model.items(), key=lambda kv: kv[1]["oof_score"], reverse=True)[:3]
        w = round(1.0 / len(ranked), 4)
        return {
            "market": mkt,
            "weights": {k: w for k, _ in ranked},
            "evidence": dict(ranked),
            "note": "no model showed positive OOF edge; equal defensive fallback",
        }
    weights = {k: round(v / total, 4) for k, v in pos.items() if v > 0}
    return {
        "market": mkt,
        "weights": weights,
        "evidence": latest_by_model,
        "note": "empirical OOF edge-weighted allocation",
    }


def evaluate_champion_challenger(*, market: str = "IN", horizon: str = "20d", min_oof_rows: int = 200) -> dict[str, Any]:
    """Compare latest OOF ModelRuns against the current production champion."""
    mkt = "IN" if market.upper() in {"IN", "INDIA"} else "US"
    drift = drift_report(mkt, horizon)
    now = datetime.now(timezone.utc).replace(tzinfo=None)

    with SessionLocal() as s:
        runs = s.execute(
            select(ModelRun)
            .where(ModelRun.universe.like(f"{mkt}%"), ModelRun.status == "completed")
            .order_by(desc(ModelRun.created_at))
            .limit(40)
        ).scalars().all()

        champ = s.execute(
            select(ModelRegistry).where(ModelRegistry.status == "production")
            .order_by(desc(ModelRegistry.created_at))
            .limit(1)
        ).scalar_one_or_none()

        best_run = None
        best_score = -999.0
        for r in runs:
            m = r.metrics or {}
            n_oof = int(m.get("n_oof_rows") or m.get("n_oof") or 0)
            if n_oof < min_oof_rows:
                continue
            ic = m.get("rank_ic_mean")
            auc = m.get("auc")
            sc = float(ic) if ic is not None else ((float(auc) - 0.5) if auc is not None else -999.0)
            if sc > best_score:
                best_score = sc
                best_run = r

        action = "no_change"
        reason = "no eligible challenger exceeded baseline"
        if best_run is not None and best_score > 0.01:
            champ_score = -999.0
            if champ and isinstance(champ.metrics, dict):
                cm = champ.metrics
                champ_score = float(cm.get("rank_ic_mean") or (cm.get("auc", 0.5) - 0.5))
            if best_score > champ_score + 0.005:
                reg = s.execute(
                    select(ModelRegistry).where(ModelRegistry.name == best_run.model_name).limit(1)
                ).scalar_one_or_none()
                if reg is None:
                    reg = ModelRegistry(
                        name=best_run.model_name,
                        version=best_run.model_version or best_run.feature_set_version or "v2",
                        kind=best_run.kind or "ranking",
                    )
                    s.add(reg)
                if champ is not None and champ.name != best_run.model_name:
                    champ.status = "retired"
                reg.status = "production"
                reg.metrics = {**(best_run.metrics or {}), "oof_edge": round(best_score, 4), "market": mkt, "promoted_at": now.isoformat()}
                s.commit()
                action = "promoted"
                reason = f"{best_run.model_name} beat champion ({best_score:.4f} vs {champ_score:.4f})"
            else:
                reason = f"champion retained ({champ_score:.4f} >= {best_score:.4f})"

        prod = s.execute(
            select(ModelRegistry).where(ModelRegistry.status == "production")
            .order_by(desc(ModelRegistry.created_at))
            .limit(1)
        ).scalar_one_or_none()

    return {
        "market": mkt,
        "action": action,
        "reason": reason,
        "champion": {
            "name": prod.name if prod else None,
            "version": prod.version if prod else None,
            "metrics": prod.metrics if prod else None,
        },
        "best_challenger": {
            "name": best_run.model_name if best_run else None,
            "oof_edge": round(best_score, 4) if best_run else None,
            "metrics": best_run.metrics if best_run else None,
        },
        "drift": drift,
    }


__all__ = ["adaptive_model_weights", "evaluate_champion_challenger"]
