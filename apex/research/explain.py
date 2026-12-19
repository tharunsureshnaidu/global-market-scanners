"""Explanation engine (§8) — every decision gets an evidence-backed read.

Two layers, both honest:

1. ``template_explanation`` — deterministic narrative built ONLY from the
   decision row's own verified fields (probabilities, bands, thresholds,
   abstain reasons, regime). Always available, zero hallucination risk.
2. ``llm_explanation`` — optional Ollama pass that rewrites the SAME
   verified evidence into prose. The prompt carries only measured
   numbers; the schema forbids inventing figures. If Ollama is down the
   template stands and ``explanation["llm"]`` records why it didn't run.

Nothing here fabricates catalysts: ``main_catalysts`` lists only what
the evidence block actually contains (news/regime/member families).
"""
from __future__ import annotations

from typing import Any

import numpy as np

from apex.logging import get_logger

log = get_logger("apex.research.explain")


def _fmt(x, nd=3):
    return f"{x:+.{nd}f}" if isinstance(x, (int, float)) and \
        np.isfinite(x) else "n/a"


def template_explanation(row: dict[str, Any]) -> dict[str, Any]:
    """Deterministic §8 payload from the row's verified fields only."""
    d, horizon = row.get("direction"), row.get("horizon", "")
    p_up, e_ret = row.get("p_up"), row.get("expected_return")
    p_pos, unc = row.get("p_positive_return"), row.get("uncertainty")
    reasons = row.get("abstain_reasons") or []
    regime = row.get("regime", "unknown")

    support, contradict = [], []
    if p_up is not None:
        if d == "UP":
            support.append(f"P(outperform)={p_up:.2f} clears the UP gate")
        elif d == "DOWN":
            support.append(f"P(outperform)={p_up:.2f} below the DOWN gate")
        else:
            support.append(f"P(outperform)={p_up:.2f} is mid-range")
    if e_ret is not None:
        support.append(f"expected return {_fmt(e_ret)} over {horizon}")
    if p_pos is not None:
        support.append(f"P(positive return)={p_pos:.2f}")
    if row.get("predictive_distribution"):
        q = row["predictive_distribution"]
        support.append(
            f"return band q05={_fmt(q.get('q05'))} "
            f"median={_fmt(q.get('median'))} q95={_fmt(q.get('q95'))}")
    for fam in row.get("supporting_families") or []:
        support.append(f"member family supports: {fam}")
    for fam in row.get("contradicting_families") or []:
        contradict.append(f"member family opposes: {fam}")
    if unc is not None and unc > 0:
        contradict.append(f"wide predictive band (±{unc:.3f})")
    if row.get("member_spread") and row["member_spread"] > 0.25:
        contradict.append(
            f"member disagreement {row['member_spread']:.2f}")
    if regime and regime != "unknown":
        support.append(f"market regime: {regime}")

    risks = list(reasons)
    if d == "ABSTAIN":
        risks.append("model declined to commit — evidence insufficient")
    if p_up is not None and 0.4 < p_up < 0.6:
        risks.append("probability near coin-flip")

    invalidation = []
    if p_up is not None:
        if d == "UP":
            invalidation.append("P(outperform) falls below the UP gate")
        elif d == "DOWN":
            invalidation.append("P(outperform) rises above the DOWN gate")
    if e_ret is not None:
        invalidation.append(
            f"expected return crosses zero (now {_fmt(e_ret)})")

    catalysts = [f"regime={regime}"] if regime != "unknown" else []

    return {
        "summary": (
            f"{row.get('symbol', '?')} {horizon}: {d}. "
            + (row.get("direction_reason") or "")
        ).strip(),
        "supporting_evidence": support[:8],
        "contradicting_evidence": contradict[:8],
        "main_catalysts": catalysts,
        "main_risks": risks[:8] or ["none flagged"],
        "invalidation_conditions": invalidation[:6],
        "source": "template",
    }


def _evidence_block(row: dict[str, Any]) -> dict[str, Any]:
    """The ONLY data the LLM sees — verified fields, nothing else."""
    return {
        "symbol": row.get("symbol"), "market": row.get("market"),
        "horizon": row.get("horizon"), "direction": row.get("direction"),
        "direction_reason": row.get("direction_reason"),
        "p_up": row.get("p_up"), "p_down": row.get("p_down"),
        "p_neutral": row.get("p_neutral"),
        "p_positive_return": row.get("p_positive_return"),
        "expected_return": row.get("expected_return"),
        "expected_excess_return": row.get("expected_excess_return"),
        "predictive_distribution": row.get("predictive_distribution"),
        "uncertainty": row.get("uncertainty"),
        "member_spread": row.get("member_spread"),
        "n_members": row.get("n_members"),
        "supporting_families": row.get("supporting_families"),
        "contradicting_families": row.get("contradicting_families"),
        "regime": row.get("regime"),
        "abstain_reasons": row.get("abstain_reasons"),
        "data_freshness": row.get("data_freshness"),
        "config": row.get("_config"),
    }


_SYSTEM = (
    "You explain quantitative trading-model output to a careful reader. "
    "Rules: (1) Use ONLY numbers present in the evidence JSON — never "
    "invent probabilities, returns, dates, or news. (2) 'main_catalysts' "
    "may only name items literally present in the evidence (regime, "
    "member families); if none, return an empty list. (3) Be concise and "
    "hedged; this is research output, not advice. (4) For ABSTAIN rows, "
    "explain WHY the model declined using abstain_reasons."
)


def llm_explanation(row: dict[str, Any], *,
                    model: str | None = None,
                    client=None) -> tuple[dict[str, Any] | None, dict]:
    """One LLM narrative for one row. Returns (payload|None, meta)."""
    from apex.ai.ollama import CLIENT
    from apex.ai.schemas import DecisionNarrative
    from apex.config import SETTINGS

    client = client or CLIENT
    model = model or SETTINGS.ollama_model_small
    meta: dict[str, Any] = {"model": model, "ok": False}
    if not SETTINGS.ollama_enabled:
        meta["error"] = "ollama disabled"
        return None, meta
    if not client.available():
        meta["error"] = "ollama unavailable"
        return None, meta

    prompt = (
        "Explain this direction decision using ONLY the evidence below.\n\n"
        f"EVIDENCE (verified model output — do not add figures):\n"
        f"{_evidence_block(row)}"
    )
    parsed, gmeta = client.generate(
        model, prompt, schema=DecisionNarrative, system=_SYSTEM,
        temperature=0.1, num_predict=600)
    meta.update({k: gmeta.get(k) for k in
                 ("ok", "elapsed_s", "eval_count", "error", "attempts")})
    if parsed is None:
        return None, meta
    return parsed.model_dump(), meta


def explain_decisions(payload: dict[str, Any], *,
                      top_n: int = 10,
                      use_llm: bool = True,
                      model: str | None = None,
                      client=None) -> dict[str, Any]:
    """Attach §8 explanations to a ``decide_market`` payload.

    Every row gets a deterministic ``explanation``; the top ``top_n``
    non-ABSTAIN rows additionally get an LLM narrative when available.
    """
    rows = payload.get("decisions") or []
    if not rows:
        return payload

    # config thresholds ride along so the LLM can cite gates
    cfg = payload.get("config") or {}
    for r in rows:
        r["_config"] = {k: cfg.get(k) for k in
                        ("up_p", "down_p", "neutral_band")}
        r["explanation"] = template_explanation(r)

    # rank candidates: decided first by |expected_return|, then p_up
    cands = [r for r in rows if r.get("direction") != "ABSTAIN"
             and r.get("expected_return") is not None]
    cands.sort(key=lambda r: abs(r["expected_return"] or 0),
               reverse=True)
    chosen = cands[:max(0, top_n)]

    llm_status = {"attempted": 0, "ok": 0, "model": model}
    if use_llm and chosen:
        for r in chosen:
            llm_status["attempted"] += 1
            try:
                narr, meta = llm_explanation(
                    r, model=model, client=client)
            except Exception as exc:  # noqa: BLE001
                narr, meta = None, {"ok": False,
                                    "error": str(exc)[:200]}
            llm_status["ok"] += int(bool(narr))
            r["explanation"]["llm"] = narr
            r["explanation"]["llm_meta"] = meta
            if not narr and llm_status["attempted"] == 1 and \
                    "unavailable" in str(meta.get("error", "")):
                llm_status["note"] = "ollama unavailable — template only"
                break  # don't retry every row against a dead server
    else:
        llm_status["note"] = "llm disabled or no decided rows"

    payload["explanation_engine"] = {
        "version": "explain_v1",
        "llm": llm_status,
        "coverage": {"rows": len(rows),
                     "template": len(rows),
                     "llm_narratives": llm_status["ok"]},
    }
    return payload


__all__ = ["template_explanation", "llm_explanation",
           "explain_decisions"]
