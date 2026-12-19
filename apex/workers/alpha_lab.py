"""Autonomous Alpha Discovery worker — runs bounded OOF hypothesis cycles."""
from __future__ import annotations

from apex.workers.base import Schedule, Worker


class AlphaDiscoveryWorker(Worker):
    name = "alpha_discovery"
    description = "Autonomous alpha search, OOF ranker benchmarks & champion gating"
    schedule = Schedule(kind="interval", seconds=21600)  # every 6h

    def run(self) -> None:
        from apex.research import alpha_lab

        summary: dict = {}
        for mkt in ("IN", "US"):
            if self.stop_requested:
                break
            try:
                res = alpha_lab.run_alpha_cycle(mkt, max_symbols=80, max_evals=6)
                summary[mkt] = {
                    "registered": res["registered"],
                    "approved": res["approved"],
                    "retired": res["retired"],
                    "champion": (res.get("champion") or {}).get("action"),
                }
            except Exception as exc:  # noqa: BLE001
                summary[mkt] = {"error": str(exc)[:150]}
        self.checkpoint("last", summary)
        self.logger.info("alpha_discovery_run", **summary)


__all__ = ["AlphaDiscoveryWorker"]
