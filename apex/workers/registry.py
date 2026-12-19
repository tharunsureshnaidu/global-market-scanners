"""Worker registry — the APEX workers.

``python -m apex worker <name> --once`` runs any of these standalone.
``python -m apex run`` starts the scheduler with all enabled workers.
"""

from __future__ import annotations

from apex.workers.alerts import AlertWorker
from apex.workers.alpha_lab import AlphaDiscoveryWorker
from apex.workers.analysis import (
    CrossMarketWorker,
    DerivativesWorker,
    FundamentalWorker,
    ScoringWorker,
    SectorMacroWorker,
    TechnicalWorker,
    VolumeLiquidityWorker,
)
from apex.workers.base import Worker
from apex.workers.briefing import MorningBriefingWorker, USMorningBriefingWorker
from apex.workers.browser import BrowserWorker
from apex.workers.documents import DocumentWorker
from apex.workers.entities import EntityResolutionWorker
from apex.workers.event_stats import EventStatsWorker
from apex.workers.evaluate import BacktestEvalWorker
from apex.workers.health import HealthWorker
from apex.workers.ir import IrWorker
from apex.workers.market_data import IndiaMarketDataWorker, USMarketDataWorker
from apex.workers.news import (
    GDELTWorker,
    IndiaFilingsWorker,
    RSSWorker,
    USFilingsWorker,
)
from apex.workers.ollama_worker import OllamaWorker
from apex.workers.ownership import OwnershipWorker
from apex.workers.predictions import PredictionWorker
from apex.workers.signals import SignalSynthesisWorker
from apex.workers.tenders import TendersWorker
from apex.workers.universe import UniverseWorker

WORKERS: dict[str, type[Worker]] = {
    # 1. Universe & reference data
    "security_universe": UniverseWorker,
    # 2-3. Market data
    "market_data_in": IndiaMarketDataWorker,
    "market_data_us": USMarketDataWorker,
    # 4-6. News & filings
    "rss_collection": RSSWorker,
    "filings_in": IndiaFilingsWorker,
    "filings_us": USFilingsWorker,
    "gdelt_news": GDELTWorker,
    "ir_pages": IrWorker,
    "ownership_in": OwnershipWorker,
    "govt_tenders": TendersWorker,
    # 7-8. Browser & documents
    "browser_collection": BrowserWorker,
    "company_documents": DocumentWorker,
    # 9-10. Intelligence AI
    "entity_resolution": EntityResolutionWorker,
    "ollama_extraction": OllamaWorker,
    # 11-17. Analysis
    "fundamental_analysis": FundamentalWorker,
    "technical_analysis": TechnicalWorker,
    "volume_liquidity": VolumeLiquidityWorker,
    "derivatives_analysis": DerivativesWorker,
    "sector_macro": SectorMacroWorker,
    "cross_market_intel": CrossMarketWorker,
    "opportunity_scoring": ScoringWorker,
    # 17b. Common signal interface — apex-native Signal rows
    "signal_synthesis": SignalSynthesisWorker,
    # 17c. Event-outcome statistics — measured post-event returns
    "event_stats": EventStatsWorker,
    # 18-19. Predictions & evaluation
    "alpha_discovery": AlphaDiscoveryWorker,
    "prediction_engine": PredictionWorker,
    "backtest_evaluation": BacktestEvalWorker,
    # 18b. Daily product — morning briefing per market
    "morning_briefing_in": MorningBriefingWorker,
    "morning_briefing_us": USMorningBriefingWorker,
    # 20-21. Alerts & health
    "alert_engine": AlertWorker,
    "health_data_quality": HealthWorker,
}


def get(name: str) -> Worker:
    if name not in WORKERS:
        raise KeyError(f"unknown worker {name!r}; choose from {sorted(WORKERS)}")
    return WORKERS[name]()
