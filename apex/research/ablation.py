"""P2e — event-context ablation.

Question: does attaching ``event_context`` (recent events + measured
EventTypeStats) to decide() evidence improve directional outcomes?

Honest framing: event_context is deliberately context-only — it never
moves the direction vote — so this ablation cannot show a *causal*
lift from the context itself. What it CAN measure:

1. **Segmented accountability** — do predictions on event-active names
   resolve differently than quiet names? (regime/confounder check)
2. **Event-type lift** — for symbols with recent events of a type,
   does realized excess return differ from the type's measured
   ``EventTypeStats`` expectation? (validates the stats engine)
3. **Gate readiness** — are there enough ``usable`` EventTypeStats and
   resolved predictions to even consider directional use?

Verdicts are evidence statements with n's — never "it works" on thin
data.
"""
from __future__ import annotations

from typing import Any

import numpy as np

_HORIZON_DAYS = {f"{days}d": days for days in (5, 10, 20, 60, 90, 126, 252)}
_MIN_GROUP_N = 15


def _direction_correct(r: dict) -> bool | None:
    d, ret = r.get("direction"), r.get("realized_return")
    if d in (None, "ABSTAIN", "NEUTRAL") or ret is None:
        return None
    return (d == "UP" and ret > 0) or (d == "DOWN" and ret < 0)


def _segment_stats(rows: list[dict]) -> dict[str, Any]:
    decided = [r for r in rows if r.get("direction") not in
               (None, "ABSTAIN", "NEUTRAL")]
    n = len(decided)
    if n == 0:
        return {"n": 0}
    hits = [c for c in (_direction_correct(r) for r in decided)
            if c is not None]
    acc = round(sum(hits) / len(hits), 4) if hits else None
    xs = [r["excess_return"] for r in decided
          if r.get("excess_return") is not None]
    return {"n": n, "accuracy": acc,
            "mean_excess": round(float(np.mean(xs)), 5) if xs else None}


def _ctx_summary(ctx: dict | None) -> dict[str, Any]:
    """Flatten the slim event_context payload decide() attaches."""
    if not ctx:
        return {"has_events": False, "n_types": 0, "max_mat": 0.0,
                "usable_types": 0}
    recent = ctx.get("recent_by_type") or ctx.get("recent") or {}
    mats = [v.get("max_materiality", 0.0)
            for v in recent.values() if isinstance(v, dict)]
    measured = ctx.get("measured") or {}
    usable = sum(1 for v in measured.values()
                 if isinstance(v, dict) and v.get("usable"))
    return {"has_events": bool(recent), "n_types": len(recent),
            "max_mat": round(max(mats) if mats else 0.0, 3),
            "usable_types": usable}


def run_event_ablation(market: str, *, horizon: str = "20d",
                       limit: int = 5000) -> dict[str, Any]:
    """Segment resolved direction predictions by event context.

    Returns per-segment accountability + an explicit verdict on
    whether directional use of event stats is currently justified.
    """
    from sqlalchemy import select

    from apex.db import SessionLocal, init_db
    from apex.models import DirectionPrediction
    from apex.research.decisions import _resolve_rows

    init_db()
    country = "IN" if market.lower() in {"india", "in"} else "US"
    horizon_days = _HORIZON_DAYS.get(horizon, 20)

    with SessionLocal() as s:
        rows = s.execute(select(DirectionPrediction).where(
            DirectionPrediction.market == country,
            DirectionPrediction.horizon == horizon)
            .order_by(DirectionPrediction.as_of_date.desc())
            .limit(limit)).scalars().all()
        preds = [{
            "symbol": r.symbol, "direction": r.direction,
            "p_up": r.p_up, "expected_return": r.expected_return,
            "as_of": r.as_of_date, "regime": r.regime or "",
            "market": country,
            "event_context": (r.evidence or {}).get("event_context"),
        } for r in rows]

    if not preds:
        return {"error": "no direction_predictions", "market": country,
                "horizon": horizon}

    results = _resolve_rows(preds, country, horizon_days)
    for r in results:
        r["ctx"] = _ctx_summary(r.get("event_context"))

    with_events = [r for r in results if r["ctx"]["has_events"]]
    quiet = [r for r in results if not r["ctx"]["has_events"]]
    usable_ctx = [r for r in results if r["ctx"]["usable_types"] > 0]

    # measured-vs-actual check: for event types with usable stats,
    # does realized excess return match the measured mean_car_post?
    stats_check = _stats_vs_realized(results)

    seg = {
        "with_events": _segment_stats(with_events),
        "quiet": _segment_stats(quiet),
        "with_usable_stats": _segment_stats(usable_ctx),
    }
    n_small = any(v.get("n", 0) < _MIN_GROUP_N for v in seg.values())
    verdict = (
        "insufficient_data — groups below n=%d or no usable "
        "EventTypeStats; keep event_context as evidence-only"
        % _MIN_GROUP_N if (n_small or not usable_ctx
                           or not stats_check["usable_types_checked"])
        else "review — segments large enough; inspect deltas manually")
    return {
        "market": country, "horizon": horizon,
        "n_predictions": len(preds), "n_resolved": len(results),
        "segments": seg, "stats_vs_realized": stats_check,
        "verdict": verdict,
        "note": "event_context never influenced the vote — this "
                "measures correlation/regime confounds, not causal "
                "lift. Directional use still requires a real ablation "
                "(vote with vs without stats).",
    }


def _stats_vs_realized(results: list[dict]) -> dict[str, Any]:
    """For predictions whose event_context cites usable type stats,
    compare measured mean_car_post vs this row's realized excess."""
    from sqlalchemy import select

    from apex.db import SessionLocal
    from apex.models import EventTypeStats

    usable = {}
    with SessionLocal() as s:
        for st in s.execute(select(EventTypeStats).where(
                EventTypeStats.usable.is_(True))).scalars().all():
            usable[(st.market, st.event_type.value
                    if hasattr(st.event_type, "value")
                    else str(st.event_type), st.horizon_days)] = st
    pairs = []
    for r in results:
        ctx = r.get("event_context") or {}
        measured = ctx.get("measured") or {}
        for et, m in measured.items():
            key = (r.get("market") or "", et, 10)
            st = usable.get(key)
            if st is not None and r.get("excess_return") is not None:
                pairs.append({"event_type": et,
                              "expected_car": st.mean_car_post,
                              "realized_excess": r["excess_return"],
                              "symbol": r.get("symbol")})
    if not pairs:
        return {"usable_types_checked": 0, "pairs": []}
    diffs = [p["realized_excess"] - (p["expected_car"] or 0.0)
             for p in pairs]
    return {"usable_types_checked": len({p["event_type"]
                                         for p in pairs}),
            "n_pairs": len(pairs),
            "mean_signed_error": round(float(np.mean(diffs)), 5),
            "pairs": pairs[:25]}


__all__ = ["run_event_ablation"]
