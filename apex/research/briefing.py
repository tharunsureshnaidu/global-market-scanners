"""§8/§9/§10 — daily morning briefing: one stock or NO_RECOMMENDATION.

Pipeline: decide() rows -> mandatory qualification gates -> at most
ONE recommendation, else an honest NO_RECOMMENDATION report with the
full gate funnel and near-miss analysis.

Design rules (directive §8/§10):
- gates are configurable, applied identically to every candidate;
- the funnel counts how many candidates passed/failed EACH gate;
- near-misses are reported with their failing gates — never promoted;
- NO_RECOMMENDATION is a first-class outcome, persisted immutably;
- the pick is the highest risk-adjusted qualifier, not the highest
  raw probability.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import numpy as np


@dataclass
class BriefingConfig:
    """Qualification gates — all configurable, none invented as fact."""
    horizon: str = "20d"
    # probability gates (on calibrated P(outperform))
    min_p_up: float = 0.62
    # economic: expected return must clear round-trip cost
    min_expected_net: float = 0.003       # ~30bps floor, IN-calibrated
    # risk gates
    max_expected_vol: float = 0.60        # horizon return dispersion cap
    max_es_q05: float = -0.20             # worst-tail quantile floor
    max_member_spread: float = 0.45
    min_members: int = 2
    min_confidence: float = 0.15
    max_uncertainty: float = 0.30
    # liquidity gate (median 20d dollar volume, quote currency)
    min_dollar_vol: float = 2e7           # ~INR 2cr / USD 20M floor
    # regime gate: block picks in these regimes (empty = off)
    blocked_regimes: tuple[str, ...] = ()
    # pick scoring: p_up adjusted by uncertainty penalty
    risk_aversion: float = 1.0


def _net_expected(row: dict[str, Any]) -> float | None:
    e = row.get("expected_return")
    return float(e) - row.get("round_trip_cost", 0.0) if e is not None else None


def qualify_row(row: dict[str, Any], cfg: BriefingConfig,
                *, dollar_vol: float | None = None,
                require_liquidity: bool = False) -> dict[str, Any]:
    """Run every gate on one decision row -> {passed, failures, detail}."""
    failures: list[dict[str, str]] = []

    def fail(gate: str, why: str) -> None:
        failures.append({"gate": gate, "reason": why})

    # G1 direction — only UP rows can qualify
    if row.get("direction") != "UP":
        fail("direction", f"direction={row.get('direction')}")
    # G2 data freshness
    fresh = row.get("data_freshness") or {}
    if fresh.get("stale"):
        fail("data", f"stale data: {fresh.get('reason') or fresh.get('age_days')}")
    # G3 member sufficiency + agreement
    if (row.get("n_members") or 0) < cfg.min_members:
        fail("members", f"n_members={row.get('n_members')}")
    if (row.get("member_spread") or 0) > cfg.max_member_spread:
        fail("disagreement",
             f"spread={row.get('member_spread')} > {cfg.max_member_spread}")
    # G4 calibrated probability
    p_up = row.get("p_outperform")
    if p_up is None:
        p_up = row.get("p_up")
    if p_up is None or p_up < cfg.min_p_up:
        fail("probability",
             f"P(outperform)={p_up} < {cfg.min_p_up}" if p_up is not None
             else "P(outperform) missing")
    # G5 net expected return after costs
    net = _net_expected(row)
    if net is None or net < cfg.min_expected_net:
        fail("economics",
             f"estimated net return={net:.4f} below {cfg.min_expected_net:.4f}"
             if net is not None else "expected return missing")
    # G6 volatility cap — missing estimate cannot verify the gate
    vol = row.get("expected_volatility")
    if vol is None:
        fail("volatility", "expected_volatility missing")
    elif vol > cfg.max_expected_vol:
        fail("volatility", f"expected_vol={vol} > {cfg.max_expected_vol}")
    # G7 downside tail — same honesty rule
    es = row.get("expected_shortfall_q05")
    if es is None:
        fail("downside", "expected_shortfall_q05 missing")
    elif es < cfg.max_es_q05:
        fail("downside", f"ES_q05={es} < {cfg.max_es_q05}")
    # G8 uncertainty/confidence — calibrated probability is mandatory
    unc = row.get("uncertainty")
    if unc is None:
        fail("uncertainty", "uncertainty missing")
    elif unc > cfg.max_uncertainty:
        fail("uncertainty", f"uncertainty={unc} > {cfg.max_uncertainty}")
    conf = row.get("confidence")
    if conf is None:
        fail("confidence", "confidence missing")
    elif conf < cfg.min_confidence:
        fail("confidence", f"confidence={conf} < {cfg.min_confidence}")
    # Missing volume must not clear the enabled liquidity gate.
    if require_liquidity and dollar_vol is None:
        fail("liquidity", "recent traded value unavailable")
    elif dollar_vol is not None and dollar_vol < cfg.min_dollar_vol:
        fail("liquidity",
             f"dollar_vol={dollar_vol:.0f} < {cfg.min_dollar_vol:.0f}")
    # G10 regime blocklist
    reg = row.get("regime") or ""
    if reg and reg in cfg.blocked_regimes:
        fail("regime", f"regime={reg} is blocked")

    return {"symbol": row.get("symbol"), "passed": not failures,
            "failures": failures}


def _pick_score(row: dict[str, Any], cfg: BriefingConfig) -> float:
    """Risk-adjusted pick score: p_up penalised by uncertainty."""
    p = row.get("p_up") or 0.0
    unc = row.get("uncertainty") or 0.5
    return float(p) - cfg.risk_aversion * float(unc)


def _dollar_vols(market: str, symbols: list[str]) -> dict[str, float]:
    """Median 20d dollar volume per symbol from stored bars."""
    from apex.analysis import prices as price_store
    out: dict[str, float] = {}
    for sym in symbols:
        try:
            df = price_store.load(market, sym)
            if df.empty or "volume" not in df.columns:
                continue
            dv = (df["close"].astype(float)
                  * df["volume"].astype(float)).tail(20).median()
            if np.isfinite(dv):
                out[sym] = float(dv)
        except Exception:  # noqa: BLE001
            continue
    return out


def _session_label(country: str) -> str:
    """Session label via the market adapter (core/markets.py).

    ``premarket``/``open``/``post_open`` vs local wall clock. Daily-bar
    inputs mean a premarket run still uses the prior close — the label
    makes the information set explicit rather than implying live opens.
    """
    try:
        from apex.core import markets as mkt
        adapter = mkt.get(country)
        if adapter is None:
            return "unknown"
        return adapter.session_label()
    except Exception:  # noqa: BLE001
        return "unknown"


def _intelligence_summary(country: str, symbols: list[str]) -> dict:
    """'What changed?' digest — failures degrade to an empty summary,
    never break the recommendation."""
    try:
        from apex.intelligence.briefing_intel import (
            intelligence_summary)
        return intelligence_summary(market=country,
                                    symbols=[s for s in symbols
                                             if s][:25])
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc)[:200], "n_events": 0,
                "groups": {}, "touched_symbols": []}


def build_briefing(
    decisions_out: dict[str, Any],
    *,
    market: str,
    cfg: BriefingConfig | None = None,
    liquidity: bool = True,
    persist: bool = True,
) -> dict[str, Any]:
    """decide() payload -> morning briefing (pick or NO_RECOMMENDATION).

    ``decisions_out`` is the dict returned by ``decisions.decide_market``
    (or an equivalent {"decisions": [...]} payload). The function is
    pure apart from the optional liquidity lookup and persistence.
    """
    cfg = cfg or BriefingConfig(horizon=decisions_out.get("horizon", "20d"))
    country = "IN" if market.lower() in {"india", "in"} else "US"
    from apex.research.decisions import _neutral_band_for

    # The modeled return is gross. Apply the same market cost proxy used by
    # direction classification before treating a candidate as investable.
    cost = _neutral_band_for(country, 0)
    rows = [{**r, "round_trip_cost": cost} for r in decisions_out.get("decisions") or []]
    screened = len(rows)

    # liquidity only for rows that survive the cheap gates first
    dv_map: dict[str, float] = {}
    if liquidity and rows:
        # pre-filter: only UP rows can qualify — liquidity lookup is
        # the expensive part, keep it to plausible finalists
        plausible = [r["symbol"] for r in rows
                     if r.get("direction") == "UP"
                     and (r.get("p_up") or 0) >= cfg.min_p_up * 0.8]
        if plausible:
            dv_map = _dollar_vols(country, plausible)

    funnel: dict[str, dict[str, int]] = {}
    qualified: list[dict[str, Any]] = []
    for r in rows:
        dv = dv_map.get(r.get("symbol"))
        res = qualify_row(r, cfg, dollar_vol=dv,
                          require_liquidity=liquidity and r.get("direction") == "UP")
        for f in res["failures"]:
            g = f["gate"]
            funnel.setdefault(g, {"pass": 0, "fail": 0})
            funnel[g]["fail"] += 1
        if res["passed"]:
            qualified.append({**r, "_dv": dv})
    # pass counts = screened - fail per gate (approximation: gates are
    # evaluated on all rows; direction gate fails non-UP early but later
    # gates still recorded — report both honestly)
    for g, c in funnel.items():
        c["pass"] = screened - c["fail"]

    qualified.sort(key=lambda r: _pick_score(r, cfg), reverse=True)

    near_misses = []
    decided = [r for r in rows if r.get("direction") != "ABSTAIN"]
    for r in sorted(decided,
                    key=lambda r: _pick_score(r, cfg), reverse=True)[:5]:
        if any(q["symbol"] == r["symbol"] for q in qualified):
            continue
        res = qualify_row(r, cfg,
                          dollar_vol=dv_map.get(r.get("symbol")),
                          require_liquidity=liquidity and r.get("direction") == "UP")
        near_misses.append({
            "symbol": r["symbol"], "direction": r["direction"],
            "p_up": r.get("p_up"),
            "failed_gates": [f["gate"] for f in res["failures"]],
            "gate_details": res["failures"]})

    regime = decisions_out.get("regime")
    feature_dates = {
        value for row in rows
        for value in (row.get("evidence") or {}).get("forecast_inputs", {}).values()
        if value
    }
    feature_date = next(iter(feature_dates)) if len(feature_dates) == 1 else None
    base = {
        "market": country, "horizon": cfg.horizon,
        "as_of": feature_date or (rows[0].get("as_of") if rows and not feature_dates else None),
        "generated_at": __import__("pandas").Timestamp.now().isoformat(),
        "regime": regime,
        "screened": screened,
        "round_trip_cost_assumption": cost,
        "gate_funnel": funnel,
        "n_qualified": len(qualified),
        "near_misses": near_misses[:3],
        "config": {k: getattr(cfg, k) for k in
                   ("min_p_up", "min_expected_net", "max_expected_vol",
                    "max_es_q05", "min_confidence", "max_uncertainty",
                    "min_dollar_vol", "blocked_regimes")},
        "meta": decisions_out.get("meta"),
        "session": _session_label(country),
        # 'What changed?' — intelligence half; independent of the
        # recommendation half and never a signal by itself.
        "what_changed": _intelligence_summary(
            country, [r.get("symbol") for r in rows[:25]]),
        "disclaimer": ("quantitative research output — a "
                       "NO_RECOMMENDATION is a valid decision; not "
                       "investment advice"),
    }

    if not qualified:
        reasons = []
        if not rows:
            reasons.append("no decision rows produced")
        elif not decided:
            reasons.append("every candidate abstained")
        else:
            # dominant failure modes across decided candidates
            counts: dict[str, int] = {}
            for r in decided:
                res = qualify_row(r, cfg,
                                  dollar_vol=dv_map.get(r.get("symbol")),
                          require_liquidity=liquidity and r.get("direction") == "UP")
                for f in res["failures"]:
                    counts[f["gate"]] = counts.get(f["gate"], 0) + 1
            reasons = [f"{g}: {n} candidates failed"
                       for g, n in sorted(counts.items(),
                                          key=lambda kv: -kv[1])[:5]]
        base.update({"verdict": "NO_RECOMMENDATION",
                     "recommendation": None,
                     "why": reasons or ["no candidate cleared all gates"]})
    else:
        pick = qualified[0]
        base.update({
            "verdict": "RECOMMENDATION",
            "recommendation": {
                "symbol": pick["symbol"],
                "direction": pick["direction"],
                "horizon": cfg.horizon,
                "p_up": pick.get("p_up"), "p_down": pick.get("p_down"),
                "p_neutral": pick.get("p_neutral"),
                "p_outperform": pick.get("p_outperform"),
                "p_underperform": pick.get("p_underperform"),
                "expected_return": pick.get("expected_return"),
                "expected_net_return": _net_expected(pick),
                "round_trip_cost_assumption": cost,
                "direction_reason": pick.get("direction_reason"),
                "expected_excess_return":
                    pick.get("expected_excess_return"),
                "expected_volatility": pick.get("expected_volatility"),
                "expected_shortfall_q05":
                    pick.get("expected_shortfall_q05"),
                "predictive_distribution":
                    pick.get("predictive_distribution"),
                "confidence": pick.get("confidence"),
                "uncertainty": pick.get("uncertainty"),
                "uncertainty_breakdown":
                    pick.get("uncertainty_breakdown"),
                "supporting_families": pick.get("supporting_families"),
                "contradicting_families": pick.get("contradicting_families"),
                "regime": pick.get("regime"),
                "data_freshness": pick.get("data_freshness"),
                "model_versions": pick.get("model_versions"),
                "evidence": pick.get("evidence"),
                "dollar_vol_20d": pick.get("_dv"),
                "pick_score": round(_pick_score(pick, cfg), 4),
                "n_qualified": len(qualified),
            },
            "runner_ups": [
                {"symbol": q["symbol"], "p_up": q.get("p_up"),
                 "expected_return": q.get("expected_return")}
                for q in qualified[1:4]],
        })

    if persist:
        try:
            from apex.ml import contracts as _c
            payload = {
                "market": country, "task": "morning_briefing",
                "horizon": cfg.horizon,
                "recommendations": ([base["recommendation"]]
                                    if base.get("recommendation") else []),
                "briefing": base,
            }
            base["persistence"] = _c.snapshot_recommendation(
                payload, as_of=date.fromisoformat(str(base["as_of"]))
                if base.get("as_of") else None)
        except Exception as exc:  # noqa: BLE001
            base["persistence"] = {"error": str(exc)[:200]}
    return base


def load_latest_decisions(market: str, horizon: str
                          ) -> dict[str, Any] | None:
    """Rebuild a decide()-shaped payload from the latest persisted
    direction_predictions snapshot (fast path — no retraining)."""
    from sqlalchemy import select

    from apex.db import SessionLocal, init_db
    from apex.models import DirectionPrediction

    init_db()
    country = "IN" if market.lower() in {"india", "in"} else "US"
    with SessionLocal() as s:
        latest = s.execute(select(
            DirectionPrediction.as_of_date).where(
            DirectionPrediction.market == country,
            DirectionPrediction.horizon == horizon
        ).order_by(DirectionPrediction.as_of_date.desc()).limit(1)
        ).scalar_one_or_none()
        if latest is None:
            return None
        rows = s.execute(select(DirectionPrediction).where(
            DirectionPrediction.market == country,
            DirectionPrediction.horizon == horizon,
            DirectionPrediction.as_of_date == latest)).scalars().all()
    for r in rows:
        if not isinstance(r.evidence, dict):
            r.evidence = {}
        if not isinstance(r.evidence.get("quantitative"), dict):
            # legacy rows stored quantitative=True as a presence flag
            r.evidence = dict(r.evidence, quantitative={})
    decisions = [{
        "symbol": r.symbol, "direction": r.direction,
        "direction_reason": r.direction_reason,
        "p_up": r.p_up, "p_down": r.p_down, "p_neutral": r.p_neutral,
        "p_positive_return": (r.evidence or {}).get("quantitative", {})
        .get("p_positive_return"),
        "p_negative_return": (r.evidence or {}).get("quantitative", {})
        .get("p_negative_return"),
        "p_outperform": r.p_outperform,
        "p_underperform": (r.evidence or {}).get("quantitative", {})
        .get("p_underperform"),
        "expected_return": r.expected_return,
        "expected_excess_return": r.expected_excess_return,
        "expected_volatility": (r.evidence or {}).get("quantitative", {})
        .get("expected_volatility"),
        "expected_shortfall_q05": (r.evidence or {}).get("quantitative", {})
        .get("expected_shortfall_q05"),
        "confidence": (r.evidence or {}).get("quantitative", {})
        .get("confidence"),
        "uncertainty": r.uncertainty,
        "uncertainty_breakdown": (r.evidence or {}).get("quantitative", {})
        .get("uncertainty_breakdown"),
        "predictive_distribution": (r.evidence or {}).get("quantitative", {})
        .get("predictive_distribution"),
        "member_spread": r.member_spread, "n_members": r.n_members,
        "supporting_families": r.supporting_families,
        "contradicting_families": r.contradicting_families,
        "regime": r.regime, "abstain_reasons": r.abstain_reasons,
        "data_freshness": (r.evidence or {}).get("data_freshness")
        or (r.evidence or {}).get("quantitative", {}).get(
            "data_freshness") or {},
        "model_versions": r.model_versions, "evidence": r.evidence,
        "as_of": str(r.as_of_date),
    } for r in rows]
    # accountability context: latest resolved eval metrics for the day
    meta = None
    try:
        from apex.models import DirectionEval
        with SessionLocal() as s2:
            ev = s2.execute(
                select(DirectionEval).where(
                    DirectionEval.market == country,
                    DirectionEval.horizon == horizon)
                .order_by(DirectionEval.as_of_date.desc(),
                          DirectionEval.created_at.desc())
                .limit(1)).scalar_one_or_none()
        if ev is not None:
            meta = {"eval_metrics": ev.metrics,
                    "n_predictions": ev.n_predictions,
                    "n_resolved": ev.n_resolved}
    except Exception:  # noqa: BLE001
        meta = None
    return {"market": country, "horizon": horizon,
            "decisions": decisions, "regime": rows[0].regime
            if rows else None, "meta": meta,
            "note": "rebuilt from persisted direction_predictions — "
                    "no retraining"}


def run_morning(market: str, *,
                horizon: str = "20d",
                limit: int = 100,
                from_db: bool = False,
                persist: bool = True,
                cfg: BriefingConfig | None = None,
                **decide_kwargs: Any) -> dict[str, Any]:
    """Full morning path: decide (or latest snapshot) -> briefing."""
    if from_db:
        payload = load_latest_decisions(market, horizon)
        if payload is None:
            return {"error": "no persisted direction_predictions — "
                             "run `apex decide` first or omit --from-db",
                    "market": market, "horizon": horizon}
    else:
        from apex.research import decisions
        payload = decisions.decide_market(
            market, horizon=horizon, limit=limit, persist=True,
            **decide_kwargs)
        if "error" in payload:
            return payload
    return build_briefing(payload, market=market, cfg=cfg,
                          persist=persist)


__all__ = ["BriefingConfig", "qualify_row", "build_briefing",
           "load_latest_decisions", "run_morning"]
