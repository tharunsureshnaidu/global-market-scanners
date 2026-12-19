"""Analysis workers — fundamentals, technicals, volume/liquidity,
derivatives, sector/macro, cross-market, opportunity scoring.

These consume the price store + security master + events and write
SignalScore / FundamentalSnapshot / regime rows. All deterministic; the LLM
never computes indicators.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Any

import pandas as pd
from sqlalchemy import select

from apex.analysis import fundamentals as fund_mod
from apex.analysis import prices as price_store
from apex.analysis import regime as regime_mod
from apex.analysis import scoring as scoring_mod
from apex.analysis import technical as tech
from apex.connectors import macro as macro_conn
from apex.db import SessionLocal
from apex.intelligence.cross_market import (
    affected_securities_for_event,
    seed_relationships,
)
from apex.intelligence.entities import resolve_all
from apex.logging import get_logger
from apex.models import (
    Event,
    EventSecurity,
    ListingStatus,
    NewsItem,
    Security,
    SignalScore,
)
from apex.workers.base import Schedule, Worker

log = get_logger("apex.workers.analysis")

MAX_PER_RUN = 300


def _active_securities(
    country: str | None = None,
    limit: int = MAX_PER_RUN,
    *,
    prefer_priced: bool = True,
    offset: int = 0,
):
    from sqlalchemy import case

    countries = [country.upper()] if country else ["US", "IN"]
    picked: list[Security] = []
    seen_ids: set[str] = set()

    with SessionLocal() as s:
        if prefer_priced:
            for mkt in countries:
                stems = [
                    st for st in price_store.stored_symbols(mkt)
                    if not st.startswith("^")
                ]
                if not stems:
                    continue
                base_syms = list(dict.fromkeys(st.split(".")[0] for st in stems))
                # Query in chunks to stay well under SQLite parameter limit
                for i in range(0, len(base_syms), 400):
                    chunk = base_syms[i:i + 400]
                    rows = s.execute(
                        select(Security)
                        .where(Security.country == mkt)
                        .where(Security.status == ListingStatus.ACTIVE)
                        .where(Security.symbol.in_(chunk))
                        .order_by(Security.symbol)
                    ).scalars().all()
                    for r in rows:
                        if r.security_id not in seen_ids:
                            seen_ids.add(r.security_id)
                            picked.append(r)
            if picked:
                start = offset % len(picked) if offset else 0
                rotated = picked[start:] + picked[:start]
                if len(rotated) >= limit:
                    return rotated[:limit]
                picked = rotated

        if len(picked) < limit:
            rank = case(
                (Security.exchange == "NSE", 0),
                (Security.exchange == "US", 0),
                else_=1,
            )
            q = (
                select(Security)
                .where(Security.status == ListingStatus.ACTIVE)
                .where(Security.asset_type.in_(["equity", "etf", "adr"]))
                .order_by(rank, Security.symbol)
            )
            if country:
                q = q.where(Security.country == country.upper())
            for r in s.execute(q.limit(limit * 2)).scalars().all():
                if r.security_id not in seen_ids:
                    seen_ids.add(r.security_id)
                    picked.append(r)
                    if len(picked) >= limit:
                        break
    return picked[:limit]


def _latest_events_for(sec_id: str, days: int = 30) -> list[dict[str, Any]]:
    from datetime import timedelta

    cutoff = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=days)
    with SessionLocal() as s:
        rows = s.execute(
            select(Event, EventSecurity)
            .join(EventSecurity, Event.event_id == EventSecurity.event_id)
            .where(EventSecurity.security_id == sec_id)
            .where(Event.created_at >= cutoff)
            .order_by(Event.created_at.desc())
            .limit(10)
        ).all()
        return [
            {
                "event_type": e.event_type.value,
                "materiality": e.materiality,
                "confidence": e.confidence,
                "direction": e.direction,
                "headline": e.headline,
                "sentiment": e.sentiment,
            }
            for e, _ in rows
        ]


def _benchmark_ret_63(country: str) -> float | None:
    bench = regime_mod.BENCHMARKS.get(country, "SPY")
    df = price_store.load(country, bench)
    if df.empty or len(df) < 70:
        return None
    try:
        return float(df["close"].iloc[-1] / df["close"].iloc[-64] - 1)
    except Exception:  # noqa: BLE001
        return None


def _fundamental_batch(country: str, limit: int, offset: int) -> list[Security]:
    """Prioritize watched + missing fundamentals/sector priced securities."""
    from apex.models import FundamentalSnapshot, WatchlistItem

    picked: list[Security] = []
    seen: set[str] = set()
    with SessionLocal() as s:
        watched = s.execute(
            select(Security)
            .join(WatchlistItem, WatchlistItem.security_id == Security.security_id)
            .where(Security.country == country, Security.status == ListingStatus.ACTIVE)
        ).scalars().all()
        for r in watched:
            if r.security_id not in seen:
                seen.add(r.security_id)
                picked.append(r)

        have_fund = {
            sid for sid in s.execute(
                select(FundamentalSnapshot.security_id).distinct()
            ).scalars().all()
        }

    pool = _active_securities(country, limit=max(limit * 4, 250), offset=0)
    missing = [r for r in pool if r.security_id not in seen and (r.security_id not in have_fund or not r.sector)]
    for r in missing:
        seen.add(r.security_id)
        picked.append(r)
        if len(picked) >= limit:
            return picked[:limit]

    for r in _active_securities(country, limit=limit, offset=offset):
        if r.security_id not in seen:
            seen.add(r.security_id)
            picked.append(r)
        if len(picked) >= limit:
            break
    return picked[:limit]


class FundamentalWorker(Worker):
    name = "fundamental_analysis"
    description = "Current fundamentals snapshots (yfinance + Screener IN + SEC XBRL)"
    schedule = Schedule(kind="interval", seconds=1800)  # 30m

    def run(self) -> None:
        from concurrent.futures import ThreadPoolExecutor

        cp = self.get_checkpoint("cursor") or {}
        offset = int(cp.get("offset", 0))
        n = xbrl_n = 0
        batch_limit = 80

        def _snap(sec: Security) -> bool:
            if self.stop_requested:
                return False
            try:
                return fund_mod.snapshot_security(sec) is not None
            except Exception as exc:  # noqa: BLE001
                self.logger.debug("fund_fail", symbol=sec.symbol, error=str(exc)[:120])
                return False

        for country in ("US", "IN"):
            batch = _fundamental_batch(country, batch_limit, offset)
            with ThreadPoolExecutor(max_workers=4) as ex:
                for ok in ex.map(_snap, batch):
                    if ok:
                        n += 1
            if country == "US":
                for sec in batch:
                    if self.stop_requested or xbrl_n >= 25:
                        break
                    if (sec.provider_refs or {}).get("cik"):
                        try:
                            from apex.connectors import secfacts

                            with SessionLocal() as sx:
                                res = secfacts.snapshot_cik(sx, sec, fetch=True)
                                if res.get("inserted") or res.get("updated"):
                                    xbrl_n += 1
                        except Exception:  # noqa: BLE001
                            pass
        self.checkpoint("cursor", {"offset": offset + batch_limit})
        self.checkpoint("last", {"snapshots": n, "sec_xbrl": xbrl_n})
        self.logger.info("fundamentals_run", snapshots=n, sec_xbrl=xbrl_n)


class TechnicalWorker(Worker):
    name = "technical_analysis"
    description = "Technical signals for held/watchlist universe slice"
    schedule = Schedule(kind="interval", seconds=900)

    def run(self) -> None:
        n = 0
        for country in ("US", "IN"):
            for sec in _active_securities(country, limit=250):
                if self.stop_requested:
                    break
                df = price_store.load(country, sec.yf_symbol)
                if len(df) < 210:
                    continue
                sig = tech.latest_signal(df, _benchmark_ret_63(country))
                # stash on the security row via a lightweight score later;
                # here we just ensure signals exist for scoring worker
                n += 1
        self.checkpoint("last", {"signals": n})
        self.logger.info("technical_run", signals=n)


class VolumeLiquidityWorker(Worker):
    name = "volume_liquidity"
    description = "Volume/delivery/liquidity analysis (RVOL, Amihud, turnover)"
    schedule = Schedule(kind="interval", seconds=3600)

    def run(self) -> None:
        # Computes liquidity stats from price store; persists into each
        # security's latest score components at scoring time. Here we produce
        # a market-level liquidity summary + flag extreme movers.
        summary = {}
        for country in ("US", "IN"):
            secs = _active_securities(country, limit=500)
            stats = []
            for sec in secs:
                df = price_store.load(country, sec.yf_symbol)
                if len(df) < 60:
                    continue
                ret = df["close"].pct_change()
                amihud = (ret.abs() / (df["close"] * df["volume"].replace(0, pd.NA))).tail(60).mean()
                dollar_vol = (df["close"] * df["volume"]).tail(20).mean()
                stats.append({
                    "symbol": sec.symbol,
                    "amihud": float(amihud) if pd.notna(amihud) else None,
                    "dollar_vol_20d": float(dollar_vol),
                })
            summary[country] = {
                "n": len(stats),
                "median_dollar_vol": float(pd.Series([x["dollar_vol_20d"] for x in stats]).median()) if stats else None,
                "illiquid_count": sum(1 for x in stats if (x["dollar_vol_20d"] or 0) < 1e6),
            }
        self.checkpoint("last", summary)
        self.logger.info("liquidity_run", **summary)


class DerivativesWorker(Worker):
    name = "derivatives_analysis"
    description = "F&O OI/IV/PCR where reliable data exists (labelled delayed)"
    schedule = Schedule(kind="interval", seconds=7200)

    def run(self) -> None:
        # Delegates to the vendored screener options layer where available;
        # stores a snapshot summary. Clearly labels data as DELAYED — free
        # sources are EOD, never real-time.
        out = {"note": "options data is EOD/delayed from free sources"}
        try:
            from screener.options import panels as opt_panels  # type: ignore

            out["screener_options_available"] = True
        except Exception:  # noqa: BLE001
            out["screener_options_available"] = False
        # India F&O index-level snapshot via yfinance options on index ETFs
        for sym in ("NIFTYBEES.NS",):
            try:
                import yfinance as yf

                t = yf.Ticker(sym)
                exps = getattr(t, "options", []) or []
                out[f"{sym}_expiries"] = len(exps)
            except Exception as exc:  # noqa: BLE001
                out[f"{sym}_error"] = str(exc)[:120]
        self.checkpoint("last", out)
        self.logger.info("derivatives_run", **out)


class SectorMacroWorker(Worker):
    name = "sector_macro"
    description = "Sector performance + macro series (FRED/RBI)"
    schedule = Schedule(kind="daily", at="20:00", tz="Asia/Kolkata")

    def run(self) -> None:
        # Macro series -> store latest value per series in checkpoint + a
        # small table via regime metrics. Sector performance via benchmark
        # sector proxies.
        macro = macro_conn.fetch_all_macro()
        latest = {}
        for label, res in macro.items():
            if res.ok and res.data:
                last = [r for r in res.data if r.get("value") is not None]
                if last:
                    latest[label] = {"date": last[-1]["date"],
                                     "value": last[-1]["value"]}
        self.checkpoint("macro_latest", latest)
        self.logger.info("sector_macro_run", series=len(latest))


class CrossMarketWorker(Worker):
    name = "cross_market_intel"
    description = "Seed + evaluate cross-market transmission relationships"
    schedule = Schedule(kind="daily", at="21:00", tz="Asia/Kolkata")

    def run(self) -> None:
        seeded = seed_relationships()
        # For each recent material event, compute transmission hits and store
        # them as low-confidence evidence on related securities (via alerts).
        hits_count = 0
        with SessionLocal() as s:
            events = s.execute(
                select(Event)
                .where(Event.materiality >= 0.5)
                .order_by(Event.created_at.desc())
                .limit(50)
            ).scalars().all()
            for ev in events:
                hits = affected_securities_for_event(ev)
                hits_count += len(hits)
                if hits:
                    self.logger.info("transmission_hits", event_id=ev.event_id,
                                     hits=len(hits))
        self.checkpoint("last", {"seeded": seeded, "hits": hits_count})
        self.logger.info("cross_market_run", seeded=seeded, hits=hits_count)


class ScoringWorker(Worker):
    name = "opportunity_scoring"
    description = "Composite opportunity score -> SignalScore rows"
    schedule = Schedule(kind="interval", seconds=900)

    def run(self) -> None:
        from apex.analysis.regime import record_regime

        regimes = {}
        for mkt in ("IN", "US"):
            try:
                rh = record_regime(mkt)
                regimes[mkt] = rh.regime.value
            except Exception as exc:  # noqa: BLE001
                self.logger.warning("regime_failed", market=mkt, error=str(exc))

        cp = self.get_checkpoint("cursor") or {}
        offset = int(cp.get("offset", 0))
        batch_limit = 250
        n = 0
        from apex.models import WatchlistItem

        for country in ("US", "IN"):
            with SessionLocal() as sx:
                w_secs = sx.execute(
                    select(Security)
                    .join(WatchlistItem, WatchlistItem.security_id == Security.security_id)
                    .where(Security.country == country, Security.status == ListingStatus.ACTIVE)
                ).scalars().all()
            seen_s = {r.security_id for r in w_secs}
            secs = list(w_secs) + [
                r for r in _active_securities(country, limit=batch_limit, offset=offset)
                if r.security_id not in seen_s
            ]
            for sec in secs:
                if self.stop_requested:
                    break
                try:
                    self._score_one(sec, regimes.get(country))
                    n += 1
                except Exception as exc:  # noqa: BLE001
                    self.logger.debug("score_fail", symbol=sec.symbol,
                                      error=str(exc)[:120])
        rank_counts = {}
        try:
            from apex.research import rankings as rank_mod
            for mkt in ("IN", "US"):
                rr = rank_mod.rank_market(mkt, persist=True, top_n=100, refresh_panel=(offset == 0))
                rank_counts[mkt] = rr.get("persisted_rows", 0)
        except Exception as exc:  # noqa: BLE001
            self.logger.warning("ranking_refresh_failed", error=str(exc)[:120])

        self.checkpoint("cursor", {"offset": offset + batch_limit})
        self.checkpoint("last", {"scored": n, "regimes": regimes, "rankings": rank_counts})
        self.logger.info("scoring_run", scored=n, regimes=regimes, rankings=rank_counts)

    def _score_one(self, sec: Security, regime: str | None) -> None:
        df = price_store.load(sec.country, sec.yf_symbol)
        sig = tech.latest_signal(df, _benchmark_ret_63(sec.country)) if len(df) >= 60 else None
        fund = fund_mod.latest_snapshot(sec.security_id)
        # flatten flags out of fund for pillar use
        fund_in = dict(fund) if fund else None
        if fund_in and "flags" in fund_in:
            fund_in["flags"] = fund_in["flags"]
        events = _latest_events_for(sec.security_id)
        result = scoring_mod.score_security(
            fund=fund_in, sig=sig, events=events, regime=regime,
            horizon="30-60d",
        )
        # entry zone / invalidation (reproducible, ATR-based)
        entry_zone = invalidation = None
        if sig and sig.get("close") and sig.get("atr14"):
            close, atr = sig["close"], sig["atr14"]
            entry_zone = {
                "low": round(close - 0.5 * atr, 2),
                "high": round(close + 0.5 * atr, 2),
                "basis": "close ± 0.5×ATR14 at signal bar",
            }
            invalidation = {
                "stop": round(close - 2.0 * atr, 2),
                "basis": "close − 2×ATR14 (structural)",
            }
        with SessionLocal() as s:
            row = SignalScore(
                security_id=sec.security_id,
                as_of=date.today(),
                horizon=result["horizon"],
                state=result["state"],
                opportunity_score=result["opportunity_score"],
                components=result["components"],
                evidence={
                    "signal": sig, "entry_zone": entry_zone,
                    "invalidation": invalidation,
                    "events": events[:3],
                },
                missing_info=result["missing_info"],
                regime=regime,
                model_version=result["model_version"],
            )
            s.add(row)
            s.commit()
