"""IR/newsroom crawler worker — polls registered company IR sources.

Sources live in ``ir_sources`` (see /api/intelligence/ir-sources);
each poll extracts press-release links or RSS items into news_items
at COMPANY_STATEMENT tier. Hourly cadence is plenty — IR pages update
on disclosure timescales, not tick timescales.
"""
from __future__ import annotations

from apex.intelligence import ir
from apex.workers.base import Schedule, Worker


class IrWorker(Worker):
    name = "ir_pages"
    description = ("Crawl registered company IR/newsroom sources -> "
                   "news_items (company-statement tier)")
    schedule = Schedule(kind="interval", seconds=3600)

    def run(self) -> None:
        ir.seed_default_ir_sources()
        stats = ir.crawl_sources()
        self.checkpoint("last", {k: v for k, v in stats.items()
                                 if k != "results"})
        for r in stats["results"]:
            if r["status"] != "ok":
                self.logger.warning("ir_source_error",
                                    symbol=r["symbol"],
                                    error=r["error"][:120])
        self.logger.info("ir_run", **{k: v for k, v in stats.items()
                                      if k != "results"})
