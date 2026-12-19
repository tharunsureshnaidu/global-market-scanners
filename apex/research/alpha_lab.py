"""Autonomous Alpha Discovery Laboratory (RD-Agent-inspired closed loop).

Orchestrates bounded alpha hypothesis testing over PIT datasets:
1. Runs ``rankings.benchmark_rankers`` (LTR + classical ML baselines).
2. Runs ``alphasearch.alpha_search`` over predefined interpretable factor blocks
   with walk-forward confirmation & multiple-testing FDR correction.
3. Registers every tested hypothesis into ``AlphaCandidate`` + ``AlphaExperiment``
   via ``contracts.upsert_alpha`` and ``contracts.advance_alpha``:
   - Statistically supported OOF edge (FDR-significant / Rank IC > 0.015) -> ``APPROVED``
   - Weak/overfit/negative edge -> ``RETIRED``
4. Triggers ``champion.evaluate_champion_challenger`` so production models only
   update when supported by out-of-sample evidence.
"""
from __future__ import annotations

from typing import Any

from sqlalchemy import desc, select

from apex.db import SessionLocal
from apex.logging import get_logger
from apex.ml import alphasearch, contracts
from apex.models import AlphaCandidate, AlphaExperiment
from apex.research import champion, rankings
from apex.research.alpha_health import alpha_health
from apex.research.experiments import record_experiment

log = get_logger("apex.research.alpha_lab")


def run_alpha_cycle(
    market: str = "IN",
    *,
    max_symbols: int = 80,
    max_evals: int = 6,
) -> dict[str, Any]:
    """Run one bounded autonomous discovery + evaluation + champion cycle."""
    mkt = "IN" if market.upper() in {"IN", "INDIA"} else "US"
    contracts.register_features()

    # 1. Cross-sectional LTR + classical ML benchmark on PIT Parquet panel
    bm = rankings.benchmark_rankers(
        mkt,
        horizon="20d",
        max_symbols=max_symbols,
        n_splits=3,
        model_names=["ridge_reg", "elastic_net", "lasso_reg", "numpy_ridge", "lgbm_reg", "lgbm_rank"],
        persist_runs=True,
    )

    # 2. Bounded alpha search across feature blocks (fast CPU-safe models)
    try:
        search = alphasearch.alpha_search(
            mkt,
            tasks=("C_outperform",),
            horizons=("20d",),
            feature_blocks=("momentum", "price_vol"),
            models=["lgbm_clf", "logistic_reg", "hgb_clf"],
            limit=30,
            max_evals=max_evals,
            wf_confirm=True,
            wf_splits=3,
        )
    except Exception as exc:  # noqa: BLE001
        search = {"error": str(exc)[:200], "candidates": []}

    registered = approved = retired = 0

    # Record LTR / regression candidates in AlphaCandidate FSM
    for row in bm.get("leaderboard", []):
        if "error" in row:
            continue
        mname = row["model"]
        name = f"pit_rank_{mkt}_{mname}_20d"
        ic = row.get("rank_ic_mean")
        ndcg = row.get("ndcg_10")
        up = contracts.upsert_alpha(
            name=name,
            definition={"model": mname, "horizon": "20d", "features": "pit_panel_v2"},
            source="alpha_lab_ranker",
            market=mkt,
            task="cross_sectional_ranking",
            rationale=f"Walk-forward OOF cross-sectional ranking with {mname}",
            metrics=row,
        )
        cid = up.get("candidate_id")
        if cid and up.get("status") == "DISCOVERED":
            registered += 1
            contracts.advance_alpha(
                cid, "VALIDATING", metrics=row, method="chrono_wf_3fold",
                notes="Queued by autonomous alpha lab",
            )
            passed = bool(ic is not None and ic >= 0.015 and (row.get("n_oof_rows") or 0) >= 500)
            target_status = "APPROVED" if passed else "RETIRED"
            contracts.advance_alpha(
                cid, target_status, metrics=row, method="rank_ic_gate",
                passed=passed,
                notes=f"OOF Rank IC={ic}, NDCG@10={ndcg}",
            )
            if passed:
                approved += 1
            else:
                retired += 1

    # Record alpha_search candidates (with multiple-testing p-values)
    cands = search.get("candidates") or search.get("evals") or []
    for c in cands[:6]:
        if not isinstance(c, dict) or "error" in c:
            continue
        cname = f"alpha_{mkt}_{c.get('feature_block', 'all')}_{c.get('model', 'clf')}_{c.get('horizon', '20d')}"
        up = contracts.upsert_alpha(
            name=cname,
            definition=c,
            source="alphasearch",
            market=mkt,
            task=str(c.get("task", "C_outperform")),
            rationale="Bounded feature-block alpha search",
            metrics=c,
        )
        cid = up.get("candidate_id")
        if cid and up.get("status") == "DISCOVERED":
            registered += 1
            contracts.advance_alpha(cid, "VALIDATING", metrics=c, method="time_split+wf")
            fdr_ok = bool(c.get("fdr_significant") or (c.get("wf_auc") or 0) >= 0.54)
            contracts.advance_alpha(
                cid, "APPROVED" if fdr_ok else "RETIRED",
                metrics=c, method="fdr_gate", passed=fdr_ok,
            )
            if fdr_ok:
                approved += 1
            else:
                retired += 1

    # Log summary experiment & evaluate champion vs challenger
    try:
        record_experiment(
            subject=f"alpha_lab:{mkt}:20d",
            gate="rank_ic>=0.015",
            variants=bm.get("leaderboard", []),
            conclusion=f"registered={registered}, approved={approved}, retired={retired}",
        )
    except Exception:  # noqa: BLE001
        pass

    champ = champion.evaluate_champion_challenger(market=mkt)
    return {
        "market": mkt,
        "registered": registered,
        "approved": approved,
        "retired": retired,
        "leaderboard": bm.get("leaderboard", []),
        "champion": champ,
    }


def lab_summary(*, market: str | None = None, limit: int = 40) -> dict[str, Any]:
    """Return AlphaCandidate, AlphaExperiment, and alpha_health summary."""
    with SessionLocal() as s:
        q = select(AlphaCandidate).order_by(desc(AlphaCandidate.updated_at)).limit(limit)
        if market:
            q = q.where(AlphaCandidate.market == market.upper())
        cands = s.execute(q).scalars().all()
        exps = s.execute(
            select(AlphaExperiment).order_by(desc(AlphaExperiment.created_at)).limit(limit)
        ).scalars().all()

    return {
        "candidates": [
            {
                "candidate_id": c.candidate_id,
                "name": c.name,
                "market": c.market,
                "task": c.task,
                "source": c.source,
                "status": c.status,
                "metrics": c.metrics,
                "updated_at": c.updated_at.isoformat() if c.updated_at else None,
            }
            for c in cands
        ],
        "experiments": [
            {
                "experiment_id": e.experiment_id,
                "candidate_id": e.candidate_id,
                "method": e.method,
                "passed": e.passed,
                "notes": e.notes,
                "metrics": e.metrics,
                "created_at": e.created_at.isoformat() if e.created_at else None,
            }
            for e in exps
        ],
        "health": alpha_health(),
    }


__all__ = ["run_alpha_cycle", "lab_summary"]
