"""Workers 2-3 — India & US market-data ingestion.

Pulls daily OHLCV via yfinance into the parquet price store in bulk batches.
Prioritizes benchmarks, already-tracked/watchlisted/event-linked symbols, and
mainboard listings (NSE before BSE numeric scrip codes; US common stocks before
warrants/units) while rotating a persistent cursor across the entire active
universe.
"""

from __future__ import annotations

from datetime import date

from sqlalchemy import case, select

from apex.analysis import prices as price_store
from apex.db import SessionLocal
from apex.logging import get_logger
from apex.models import (
    EventSecurity,
    IrSource,
    ListingStatus,
    Security,
    WatchlistItem,
)
from apex.workers.base import Schedule, Worker

log = get_logger("apex.workers.market_data")

BENCHMARKS = {"IN": "^NSEI", "US": "SPY"}
HOT_PER_RUN = 100
WATCHED_PER_RUN = 25
ROTATE_PER_RUN = 150


def _active_symbols(country: str, limit: int | None = None) -> list[Security]:
    """Return active securities prioritized by exchange/listing quality."""
    with SessionLocal() as s:
        if country.upper() == "IN":
            rank = case(
                (Security.exchange == "NSE", 0),
                (Security.exchange == "NSE-SME", 1),
                else_=2,
            )
        else:
            rank = case(
                (~Security.symbol.contains("-"), 0),
                else_=1,
            )
        q = (
            select(Security)
            .where(Security.country == country.upper())
            .where(Security.status == ListingStatus.ACTIVE)
            .order_by(rank, Security.symbol)
        )
        if limit is not None:
            q = q.limit(limit)
        return list(s.execute(q).scalars().all())


def _hot_yf_symbols(country: str) -> tuple[list[str], list[str]]:
    """Symbols already tracked locally or referenced by watchlists/events/IR."""
    mkt = country.upper()
    hot: list[str] = []
    seen: set[str] = set()

    def add(sym: str | None) -> None:
        if sym and sym not in seen:
            seen.add(sym)
            hot.append(sym)

    add(BENCHMARKS.get(mkt))
    for stem in price_store.stored_symbols(mkt):
        if not stem.startswith("_"):
            add(stem)

    with SessionLocal() as s:
        wl_secs = s.execute(
            select(Security)
            .join(WatchlistItem, WatchlistItem.security_id == Security.security_id)
            .where(Security.country == mkt, Security.status == ListingStatus.ACTIVE)
            .order_by(WatchlistItem.added_at.desc(), WatchlistItem.item_id)
        ).scalars().all()
        watched = list(dict.fromkeys(sec.yf_symbol for sec in wl_secs if sec.yf_symbol))
        for symbol in watched:
            add(symbol)

        ev_secs = s.execute(
            select(Security)
            .join(EventSecurity, EventSecurity.security_id == Security.security_id)
            .where(Security.country == mkt)
            .limit(100)
        ).scalars().all()
        for sec in ev_secs:
            add(sec.yf_symbol)

        ir_syms = s.execute(
            select(IrSource.symbol).where(
                IrSource.market == mkt, IrSource.enabled.is_(True)
            )
        ).scalars().all()
        for sym in ir_syms:
            add(f"{sym}.NS" if mkt == "IN" and "." not in sym else sym)

    return hot, watched


class _MarketDataWorker(Worker):
    market: str = ""
    checkpoint_key = "price_cursor"

    def _symbols(self) -> list[Security]:
        return _active_symbols(self.market, limit=None)

    def run(self) -> None:
        secs = self._symbols()
        if not secs:
            self.logger.warning(
                "no_symbols",
                market=self.market,
                hint="run security_universe worker first",
            )
            return

        hot, watched = _hot_yf_symbols(self.market)
        hot_cp = self.get_checkpoint("hot_cursor") or {}
        hot_start = int(hot_cp.get("cursor", 0))
        if hot_start >= len(hot):
            hot_start = 0
        hot_batch = hot[hot_start : hot_start + HOT_PER_RUN]
        # Always keep the market benchmark fresh on every run.
        bench = BENCHMARKS.get(self.market)
        if bench and bench not in hot_batch:
            hot_batch = [bench] + hot_batch
        next_hot = (hot_start + HOT_PER_RUN) % max(len(hot), 1)
        if len(hot) <= HOT_PER_RUN:
            next_hot = 0

        cp = self.get_checkpoint(self.checkpoint_key) or {}
        start = int(cp.get("cursor", 0))
        if start >= len(secs):
            start = 0
        batch_secs = secs[start : start + ROTATE_PER_RUN]
        rotate_yfs = [sec.yf_symbol for sec in batch_secs if sec.yf_symbol]

        combined = list(dict.fromkeys([*watched[:WATCHED_PER_RUN], *hot_batch, *rotate_yfs]))
        res = price_store.update_batch(
            self.market,
            combined,
            period_new="2y",
            lookback_days=14,
            min_deep_bars=300,
            batch_size=50,
            sleep=0.4,
        )

        new_cursor = start + len(batch_secs)
        if new_cursor >= len(secs):
            new_cursor = 0

        self.checkpoint("hot_cursor", {"cursor": next_hot, "total_hot": len(hot)})
        self.checkpoint(
            self.checkpoint_key,
            {
                "cursor": new_cursor,
                "universe": len(secs),
                "ok": res["ok"],
                "fail": res["fail"],
                "as_of": str(date.today()),
            },
        )
        self.logger.info(
            "market_data_run",
            market=self.market,
            processed=len(combined),
            cursor=new_cursor,
            universe=len(secs),
            ok=res["ok"],
            fail=res["fail"],
        )


class IndiaMarketDataWorker(_MarketDataWorker):
    name = "market_data_in"
    description = "India daily OHLCV (NSE/BSE/SME) -> parquet"
    market = "IN"
    schedule = Schedule(kind="interval", seconds=900)


class USMarketDataWorker(_MarketDataWorker):
    name = "market_data_us"
    description = "US daily OHLCV (NYSE/NASDAQ) -> parquet"
    market = "US"
    schedule = Schedule(kind="interval", seconds=900)
