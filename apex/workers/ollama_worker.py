"""Worker 10 — Ollama extraction & classification.

Consumes unprocessed news items + filings and produces structured
classifications/events. Strategy per spec:
- cheap deterministic classifier already ran at ingest
- LLM only refines items that are (a) financial, (b) materiality >= threshold,
  or (c) event-typed — a small model for routine work
- structured output validated by Pydantic; on failure fall back to the
  deterministic classification already stored
- model version stamped on every output for later evaluation

If Ollama is unavailable the worker still links deterministic events (via
``create_event_from_classification``) so the pipeline never stalls.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import select

from apex.ai import ollama as ollama_mod
from apex.ai.ollama import CLIENT
from apex.ai.schemas import EventExtraction, NewsClassification
from apex.config import SETTINGS
from apex.db import SessionLocal
from apex.intelligence.events import create_event_from_classification
from apex.logging import get_logger
from apex.models import NewsItem
from apex.workers.base import Schedule, Worker

log = get_logger("apex.workers.ollama")

# Only spend LLM time on items that pass this bar.
LLM_MATERIALITY_FLOOR = 0.35
# Items at/above this materiality get a second pass with the LARGE model
# (deep event extraction) — expensive, so reserved for triggered events.
DEEP_MATERIALITY_FLOOR = 0.7
DEEP_PER_RUN = 5  # hard cap: CPU inference is slow on the laptop target

PROMPT_TEMPLATE = """You are a financial news classifier for a stock-market \
research system covering Indian (NSE/BSE) and US (NYSE/NASDAQ) equities.

Rules:
- Report ONLY what the text supports. Never invent companies, numbers, or events.
- event_type must be one of the allowed categories; use "other" if unclear.
- materiality: 0.0 trivial -> 1.0 market-moving. Be conservative.
- sentiment: directional implication for the mentioned companies (-1..+1).
- key_facts: short VERBATIM quotes carrying the key facts (no paraphrase).

Publisher: {publisher}
Title: {title}

Article:
{content}
"""

DEEP_PROMPT_TEMPLATE = """You are a senior equity research analyst covering \
Indian (NSE/BSE) and US (NYSE/NASDAQ) markets.

Extract the market-moving event from this article. Rules:
- Report ONLY what the text supports. Never invent companies, numbers, dates.
- Distinguish announced plans from completed facts.
- facts: verbatim short quotes carrying key facts. contradictions: any \
conflicting claims in the text, else empty.
- needs_verification: true unless the article is an official disclosure.

Publisher: {publisher}
Title: {title}

Article:
{content}
"""


class OllamaWorker(Worker):
    name = "ollama_extraction"
    description = "LLM classification/event-extraction for relevant news"
    schedule = Schedule(kind="interval", seconds=300)

    def run(self) -> None:
        stats = {"llm_ok": 0, "llm_fail": 0, "fallback": 0,
                 "events": 0, "skipped": 0}
        llm_small_ok = (
            SETTINGS.ollama_enabled
            and CLIENT.available()
            and CLIENT.has_model(SETTINGS.ollama_model_small)
        )
        llm_large_ok = llm_small_ok and CLIENT.has_model(
            SETTINGS.ollama_model_large
        )
        batch_limit = SETTINGS.llm_batch_size * 4 if llm_small_ok else 500
        with SessionLocal() as s:
            # Candidates: financial items not yet LLM-processed. The
            # deterministic classifier already ran; we refine the worthwhile.
            items = s.execute(
                select(NewsItem)
                .where(NewsItem.processed == False)  # noqa: E712
                .limit(batch_limit)
            ).scalars().all()

        deep_budget = DEEP_PER_RUN
        for item in items:
            if self.stop_requested:
                break
            cls = item.classification or {}
            material = float(cls.get("materiality") or 0)
            is_fin = bool(cls.get("is_financial_news"))
            worth_llm = is_fin and material >= LLM_MATERIALITY_FLOOR

            final_cls = cls
            model_version = None
            if worth_llm and llm_small_ok:
                prompt = PROMPT_TEMPLATE.format(
                    publisher=item.publisher, title=item.title,
                    content=(item.content or "")[:6000],
                )
                out, meta = CLIENT.generate(
                    SETTINGS.ollama_model_small, prompt,
                    schema=NewsClassification, temperature=0.1,
                    num_predict=700,
                )
                if out is not None:
                    final_cls = out.model_dump()
                    # Never lose deterministic mentions — small models drop
                    # tickers on thin texts (e.g. "AAC-WT files 10-Q").
                    final_cls["companies_mentioned"] = sorted(
                        set(cls.get("companies_mentioned") or [])
                        | set(final_cls.get("companies_mentioned") or [])
                    )
                    if not final_cls["companies_mentioned"]:
                        from apex.intelligence.entities import (
                            candidate_symbols_from_text,
                        )
                        final_cls["companies_mentioned"] = (
                            candidate_symbols_from_text(item.title)[:10]
                        )
                    final_cls["classifier"] = "ollama_small"
                    final_cls["market"] = cls.get("market")
                    stats["llm_ok"] += 1
                    model_version = f"{SETTINGS.ollama_model_small}@apex_v1"
                else:
                    stats["llm_fail"] += 1

                # Deep pass: large model on high-materiality items only.
                mat = float(final_cls.get("materiality") or 0)
                if (
                    mat >= DEEP_MATERIALITY_FLOOR
                    and deep_budget > 0
                    and llm_large_ok
                ):
                    deep_budget -= 1
                    deep, dmeta = CLIENT.generate(
                        SETTINGS.ollama_model_large,
                        DEEP_PROMPT_TEMPLATE.format(
                            publisher=item.publisher, title=item.title,
                            content=(item.content or "")[:8000],
                        ),
                        schema=EventExtraction, temperature=0.1,
                        num_predict=900,
                    )
                    if deep is not None:
                        dd = deep.model_dump()
                        final_cls["deep_analysis"] = dd
                        final_cls["classifier"] = "ollama_small+large"
                        # Merge better entity/country coverage from deep pass.
                        final_cls["companies_mentioned"] = sorted(
                            set(final_cls.get("companies_mentioned") or [])
                            | set(dd.get("companies") or [])
                        )
                        if dd.get("countries"):
                            final_cls["country"] = dd["countries"][0]
                        stats["deep_ok"] = stats.get("deep_ok", 0) + 1
                        model_version = (
                            f"{SETTINGS.ollama_model_small}+"
                            f"{SETTINGS.ollama_model_large}@apex_v1"
                        )
                    else:
                        stats["deep_fail"] = stats.get("deep_fail", 0) + 1
            elif is_fin:
                stats["fallback"] += 1
            else:
                stats["skipped"] += 1
                # still mark processed so we don't rescan forever
                with SessionLocal() as s2:
                    row = s2.get(NewsItem, item.item_id)
                    if row:
                        row.processed = True
                        s2.commit()
                continue

            # Persist refined classification + create event
            with SessionLocal() as s2:
                row = s2.get(NewsItem, item.item_id)
                if row is None:
                    continue
                row.classification = final_cls
                row.processed = True
                s2.commit()
                ev = create_event_from_classification(
                    row, final_cls, model_version=model_version
                )
                if ev is not None:
                    stats["events"] += 1

        # Corroboration pass (cheap, deterministic)
        try:
            from apex.intelligence.events import corroborate_events

            corroborate_events()
        except Exception as exc:  # noqa: BLE001
            log.warning("corroborate_failed", error=str(exc))

        self.checkpoint("last", stats)
        self.logger.info("ollama_run", **stats)
