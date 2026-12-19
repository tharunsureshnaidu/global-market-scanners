"""Intelligence Orchestrator — investigation planning + execution.

Blueprint Part 3: receives an investigation request, resolves entities,
retrieves knowledge, selects registered capabilities, executes tasks
within a budget, adapts on intermediate findings, and persists the
complete trail (Investigation + InvestigationTask rows).

Deterministic control flow — LLMs may later assist planning, but v1
plans are rule-based per investigation kind. Budgets are hard limits;
exhaustion yields status=ABORTED with partial results preserved.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from sqlalchemy import select

from apex.db import SessionLocal, init_db
from apex.logging import get_logger
from apex.models import (Investigation, InvestigationStatus,
                         InvestigationTask, InvestigationTaskStatus)
from apex.orchestrator import capabilities as caps

log = get_logger("apex.orchestrator")

ORCHESTRATOR_VERSION = "orchestrator_v1"


@dataclass
class InvestigationBudget:
    max_tasks: int = 12
    max_seconds: float = 300.0
    max_failures: int = 3          # consecutive capability failures


# kind -> ordered capability plan. ``$symbol``/``$market`` are
# substituted from resolved entities at plan time.
_PLANS: dict[str, list[dict[str, Any]]] = {
    "company": [
        {"cap": "entity.resolve", "needs_symbol": True},
        {"cap": "prices.summary", "needs_symbol": True},
        {"cap": "events.recent", "needs_symbol": True, "hours": 168},
        {"cap": "news.recent", "needs_symbol": True, "days": 14,
         "optional": True},
        {"cap": "insider.activity", "needs_symbol": True,
         "days": 180, "optional": True},
        {"cap": "events.measured", "needs_symbol": True,
         "optional": True},
        {"cap": "ownership.latest", "needs_symbol": True},
        {"cap": "fundamentals.snapshot", "needs_symbol": True},
        {"cap": "intel.summary", "hours": 48},
        {"cap": "market.regime"},
        {"cap": "verdict.assess", "needs_symbol": True,
         "optional": True},
    ],
    "market": [
        {"cap": "market.regime"},
        {"cap": "intel.summary", "hours": 48},
        {"cap": "events.recent", "hours": 48},
    ],
    "event": [
        {"cap": "events.recent", "hours": 168},
        {"cap": "intel.summary", "hours": 48},
    ],
    "anomaly": [
        {"cap": "entity.resolve", "needs_symbol": True},
        {"cap": "prices.summary", "needs_symbol": True},
        {"cap": "events.recent", "needs_symbol": True, "hours": 168},
        {"cap": "news.recent", "needs_symbol": True, "days": 14,
         "optional": True},
        {"cap": "insider.activity", "needs_symbol": True, "days": 90,
         "optional": True},
        {"cap": "events.measured", "needs_symbol": True,
         "optional": True},
        {"cap": "ownership.latest", "needs_symbol": True},
        {"cap": "verdict.assess", "needs_symbol": True,
         "optional": True},
        {"cap": "intel.summary", "hours": 48},
    ],
    "institutional": [
        {"cap": "events.recent", "hours": 168},
        {"cap": "intel.summary", "hours": 72},
        {"cap": "ownership.latest", "needs_symbol": True,
         "optional": True},
    ],
    "user": [  # free-form: symbol-centric company investigation
        {"cap": "entity.resolve", "needs_symbol": True},
        {"cap": "prices.summary", "needs_symbol": True},
        {"cap": "events.recent", "needs_symbol": True, "hours": 168},
        {"cap": "news.recent", "needs_symbol": True, "days": 14,
         "optional": True},
        {"cap": "insider.activity", "needs_symbol": True, "days": 90,
         "optional": True},
        {"cap": "events.measured", "needs_symbol": True,
         "optional": True},
        {"cap": "ownership.latest", "needs_symbol": True,
         "optional": True},
        {"cap": "fundamentals.snapshot", "needs_symbol": True,
         "optional": True},
        {"cap": "verdict.assess", "needs_symbol": True,
         "optional": True},
        {"cap": "intel.summary", "hours": 48},
    ],
}

# Adaptive follow-ups: when a task's output meets a condition, append
# extra capabilities. Deterministic rules — evidence-driven, v1.
_FOLLOWUPS: list[dict[str, Any]] = [
    {"when_cap": "events.recent",
     "when": lambda out: any(
         e.get("materiality", 0) >= 0.6 for e in
         (out.get("events") or [])),
     "add": [{"cap": "ownership.latest", "needs_symbol": True,
              "reason": "material event -> check ownership context"},
             {"cap": "fundamentals.snapshot", "needs_symbol": True,
              "optional": True,
              "reason": "material event -> check fundamentals"}]},
    {"when_cap": "insider.activity",
     "when": lambda out: (out.get("n_sell_side") or 0) >= 2
     and (out.get("n_events") or 0) >= 3,
     "add": [{"cap": "events.recent", "needs_symbol": True,
              "hours": 720,
              "reason": "clustered insider selling -> wider event "
                        "window"}]},
    {"when_cap": "ownership.latest",
     "when": lambda out: bool(
         (out.get("snapshot") or {}).get("qoq_delta", {})
         .get("promoter_pp") is not None
         and abs((out.get("snapshot") or {})
                 .get("qoq_delta", {}).get("promoter_pp") or 0) >= 1.0),
     "add": [{"cap": "events.recent", "needs_symbol": True,
              "hours": 720,
              "reason": "promoter delta -> wider event window"}]},
]


def _resolve_symbol_query(query: str, market: str) -> str | None:
    """Best-effort symbol extraction: exact/name match first, then tokens."""
    import re
    from apex.intelligence.entities import resolve_name, resolve_symbol

    q = (query or "").strip()
    if len(q.split()) >= 2:
        nm = resolve_name(q, market)
        if nm is not None:
            return nm.symbol
    for tok in re.findall(r"[A-Za-z][A-Za-z0-9&\-]{1,20}", q):
        t = tok.upper()
        for cand in (t, f"{t}.NS", f"{t}.BO"):
            if resolve_symbol(cand, market) is not None:
                return t
    if q:
        nm = resolve_name(q, market)
        if nm is not None:
            return nm.symbol
    return None


def plan_investigation(kind: str, query: str, *,
                       market: str = "IN",
                       symbol: str | None = None) -> dict[str, Any]:
    """Build the task plan for an investigation kind."""
    kind = (kind or "user").lower()
    if kind not in _PLANS:
        kind = "user"
    sym = symbol or _resolve_symbol_query(query, market.upper())
    mkt = market.upper()
    plan = []
    for i, step in enumerate(_PLANS[kind]):
        if step.get("needs_symbol") and not sym:
            if step.get("optional"):
                continue
            plan.append({"seq": i, "capability_id": step["cap"],
                         "inputs": {"market": mkt},
                         "skipped_reason": "no symbol resolved"})
            continue
        inputs = {"market": mkt}
        if sym:
            inputs["symbol"] = sym
        for k, v in step.items():
            if k not in {"cap", "needs_symbol", "optional", "reason"}:
                inputs[k] = v
        plan.append({"seq": i, "capability_id": step["cap"],
                     "inputs": inputs,
                     "optional": bool(step.get("optional"))})
    return {"kind": kind, "symbol": sym, "market": mkt, "plan": plan}


def run_investigation(kind: str, query: str, *,
                      market: str = "IN",
                      symbol: str | None = None,
                      budget: InvestigationBudget | None = None,
                      persist: bool = True) -> dict[str, Any]:
    """Execute a full investigation; returns the persisted result."""
    init_db()
    budget = budget or InvestigationBudget()
    t0 = time.time()
    spec = plan_investigation(kind, query, market=market, symbol=symbol)

    inv = Investigation(
        kind=spec["kind"], query=query,
        entities={"symbol": spec["symbol"], "market": spec["market"]},
        status=InvestigationStatus.RUNNING,
        budget={"max_tasks": budget.max_tasks,
                "max_seconds": budget.max_seconds,
                "max_failures": budget.max_failures},
        plan=[{"seq": p["seq"], "capability_id": p["capability_id"],
               "inputs": p["inputs"],
               "skipped_reason": p.get("skipped_reason")}
              for p in spec["plan"]],
        n_tasks=len(spec["plan"]))
    if persist:
        with SessionLocal() as s:
            s.add(inv)
            s.commit()
            inv_id = inv.inv_id
    else:
        inv_id = inv.inv_id  # transient

    results: dict[str, dict[str, Any]] = {}
    n_done = n_fail = 0
    consec_fail = 0
    aborted = False
    queue = [p for p in spec["plan"] if "skipped_reason" not in p]

    def _exec(p: dict[str, Any]) -> dict[str, Any]:
        cap = caps.get_capability(p["capability_id"])
        if cap is None:
            return {"ok": False, "error": "unknown capability",
                    "capability_id": p["capability_id"]}
        return cap.run(p["inputs"]).__dict__

    while queue and not aborted:
        if time.time() - t0 > budget.max_seconds:
            aborted = True
            break
        if n_done + n_fail >= budget.max_tasks:
            aborted = True
            break
        if consec_fail >= budget.max_failures:
            aborted = True
            break
        p = queue.pop(0)
        cap = caps.get_capability(p["capability_id"])
        task = InvestigationTask(
            investigation_id=inv_id, seq=p["seq"],
            capability_id=p["capability_id"],
            inputs=p["inputs"], status=InvestigationTaskStatus.RUNNING,
            started_at=datetime.utcnow())
        if persist:
            with SessionLocal() as s:
                s.add(task)
                s.commit()
                task_id = task.task_id
        else:
            task_id = task.task_id
        res = _exec(p)
        ok = bool(res.get("ok"))
        results[p["capability_id"]] = res
        n_done += 1
        consec_fail = 0 if ok else consec_fail + 1
        n_fail += 0 if ok else 1

        # adaptive follow-ups
        for fu in _FOLLOWUPS:
            if fu["when_cap"] != p["capability_id"]:
                continue
            out = res.get("output") or {}
            try:
                hit = fu["when"](out)
            except Exception:  # noqa: BLE001
                hit = False
            if hit:
                have = {q["capability_id"] for q in queue}
                have |= set(results)
                for add in fu["add"]:
                    if add["cap"] in have:
                        continue
                    inputs = {"market": spec["market"]}
                    if spec["symbol"]:
                        inputs["symbol"] = spec["symbol"]
                    for k, v in add.items():
                        if k not in {"cap", "needs_symbol", "optional",
                                     "reason"}:
                            inputs[k] = v
                    queue.append({"seq": 100 + len(queue),
                                  "capability_id": add["cap"],
                                  "inputs": inputs,
                                  "optional": bool(add.get("optional")),
                                  "reason": add.get("reason", "")})

        if persist:
            with SessionLocal() as s:
                t = s.get(InvestigationTask, task_id)
                t.status = (InvestigationTaskStatus.COMPLETED if ok
                            else InvestigationTaskStatus.FAILED)
                t.output = res.get("output") or {}
                t.evidence = res.get("evidence") or []
                t.limitations = res.get("limitations") or []
                t.error = res.get("error")
                t.elapsed_s = res.get("elapsed_s")
                t.finished_at = datetime.utcnow()
                s.commit()

    # ---- final report -------------------------------------------------
    findings = []
    evidence_all: list[dict] = []
    limitations_all: list[str] = []
    for cid, res in results.items():
        cap = caps.get_capability(cid)
        findings.append({
            "capability": cid,
            "name": cap.name if cap else cid,
            "ok": res.get("ok"),
            "summary": _summarize(cid, res.get("output") or {}),
            "error": res.get("error"),
        })
        evidence_all.extend(res.get("evidence") or [])
        limitations_all.extend(res.get("limitations") or [])

    report = {
        "investigation_id": inv_id,
        "kind": spec["kind"], "query": query,
        "entities": {"symbol": spec["symbol"], "market": spec["market"]},
        "status": ("aborted" if aborted else
                   "completed" if n_fail == 0 or n_done > 0
                   else "failed"),
        "n_tasks": n_done, "n_failed": n_fail,
        "elapsed_s": round(time.time() - t0, 2),
        "findings": findings,
        "evidence": evidence_all[:50],
        "limitations": sorted(set(limitations_all))[:20],
        "budget": {"max_tasks": budget.max_tasks,
                   "max_seconds": budget.max_seconds,
                   "aborted_reason": ("time" if aborted and
                                      time.time() - t0 >
                                      budget.max_seconds else
                                      "tasks" if aborted else None)},
        "model_version": ORCHESTRATOR_VERSION,
        "disclaimer": ("research output assembled from registered "
                       "capabilities — findings are evidence-linked, "
                       "not recommendations"),
    }

    if persist:
        with SessionLocal() as s:
            row = s.get(Investigation, inv_id)
            row.status = (InvestigationStatus.ABORTED if aborted
                          else InvestigationStatus.COMPLETED)
            row.n_completed = n_done
            row.elapsed_s = report["elapsed_s"]
            row.completed_at = datetime.utcnow()
            row.result = report
            s.commit()
    return report


def _summarize(cid: str, out: dict[str, Any]) -> str:
    """One-line human summary per capability output."""
    if cid == "entity.resolve":
        return (f"resolved -> {out.get('symbol')} ({out.get('via')})"
                if out.get("resolved") else "no security matched")
    if cid == "prices.summary":
        if not out.get("bars"):
            return "no price history"
        return (f"{out['bars']} bars to {out.get('last')}; "
                f"20d ret {out.get('ret_20d')}; "
                f"vol {out.get('vol_20d')}")
    if cid == "events.recent":
        return f"{out.get('n', 0)} events in window"
    if cid == "ownership.latest":
        snap = out.get("snapshot") or {}
        return (f"pattern {snap.get('pattern_date')}: promoter "
                f"{snap.get('promoter_pct')}%"
                if snap else "no ownership snapshot")
    if cid == "fundamentals.snapshot":
        return ("snapshot @ " + str((out.get("snapshot") or {})
                                    .get("period_end"))
                if out.get("snapshot") else "no fundamentals")
    if cid == "insider.activity":
        return (f"{out.get('n_events', 0)} insider/pledge events "
                f"({out.get('n_buy_side', 0)} buy-side, "
                f"{out.get('n_sell_side', 0)} sell-side)")
    if cid == "news.recent":
        return f"{out.get('n', 0)} news items mention symbol"
    if cid == "events.measured":
        return (f"{out.get('n_recent', 0)} recent events; "
                f"{out.get('n_usable_types', 0)} measured event types "
                f"with usable stats")
    if cid == "intel.summary":
        return f"{out.get('n_events', 0)} intel events " \
               f"({out.get('n_verified', 0)} verified)"
    if cid == "market.regime":
        regs = out.get("regimes") or []
        return f"latest regime {regs[0]['regime']}" if regs else "none"
    if cid == "verdict.assess":
        return (f"{out.get('symbol')} -> {out.get('verdict')} "
                f"(conf {out.get('confidence')})"
                if out.get("verdict") else "no verdict")
    return ""


def get_investigation(inv_id: str) -> dict[str, Any] | None:
    init_db()
    with SessionLocal() as s:
        inv = s.get(Investigation, inv_id)
        if inv is None:
            return None
        return {
            "investigation_id": inv.inv_id, "kind": inv.kind,
            "query": inv.query, "status": inv.status.value,
            "entities": inv.entities, "budget": inv.budget,
            "n_tasks": inv.n_tasks, "n_completed": inv.n_completed,
            "elapsed_s": inv.elapsed_s,
            "created_at": str(inv.created_at),
            "completed_at": str(inv.completed_at)
            if inv.completed_at else None,
            "result": inv.result,
            "tasks": [{
                "seq": t.seq, "capability_id": t.capability_id,
                "status": t.status.value, "error": t.error,
                "elapsed_s": t.elapsed_s,
                "inputs": t.inputs,
            } for t in inv.tasks],
        }


def list_investigations(limit: int = 50) -> list[dict[str, Any]]:
    init_db()
    with SessionLocal() as s:
        rows = s.execute(select(Investigation).order_by(
            Investigation.created_at.desc()).limit(limit)).scalars().all()
        return [{
            "investigation_id": i.inv_id, "kind": i.kind,
            "query": i.query[:120], "status": i.status.value,
            "n_tasks": i.n_tasks, "n_completed": i.n_completed,
            "elapsed_s": i.elapsed_s,
            "created_at": str(i.created_at),
        } for i in rows]


__all__ = ["InvestigationBudget", "plan_investigation",
           "run_investigation", "get_investigation",
           "list_investigations"]
