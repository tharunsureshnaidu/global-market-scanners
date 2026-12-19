"""Ownership & dealing worker — NSE shareholding patterns, bulk/block
deals, FII/DII flows, SAST Reg-29, PIT insider & SHP pledge extraction.
"""
from __future__ import annotations

from apex.workers.base import Schedule, Worker

SHAREHOLDING_SLICE = 20  # symbols per run


def _priority_in_symbols(limit: int = 20) -> list[str]:
    from sqlalchemy import desc, select
    from apex.analysis import prices as price_store
    from apex.db import SessionLocal
    from apex.models import Security, SignalScore, WatchlistItem

    picked: list[str] = []
    seen: set[str] = set()
    with SessionLocal() as s:
        for sym in s.execute(
            select(Security.symbol)
            .join(WatchlistItem, WatchlistItem.security_id == Security.security_id)
            .where(Security.country == "IN")
        ).scalars().all():
            base = sym.split(".")[0]
            if base not in seen:
                seen.add(base)
                picked.append(base)
        for sym in s.execute(
            select(Security.symbol)
            .join(SignalScore, SignalScore.security_id == Security.security_id)
            .where(Security.country == "IN")
            .order_by(desc(SignalScore.opportunity_score))
            .limit(40)
        ).scalars().all():
            base = sym.split(".")[0]
            if base not in seen:
                seen.add(base)
                picked.append(base)
            if len(picked) >= limit:
                break
    if len(picked) < limit:
        for st in sorted(price_store.stored_symbols("IN")):
            if st.startswith("^"):
                continue
            base = st.split(".")[0]
            if base not in seen:
                seen.add(base)
                picked.append(base)
            if len(picked) >= limit:
                break
    return picked[:limit]


class OwnershipWorker(Worker):
    name = "ownership_in"
    description = ("NSE shareholding patterns + bulk/block deals + SAST + "
                   "FII/DII + pledge -> ownership & insider events")
    schedule = Schedule(kind="interval", seconds=21600)  # 6h autonomous cycle

    def run(self) -> None:
        from apex.analysis import prices as price_store
        from apex.intelligence import ownership as ow

        stats: dict = {}

        # 1. market-wide deals (same-day disclosures)
        try:
            stats["deals"] = ow.ingest_deals(market="IN")
        except Exception as exc:  # noqa: BLE001
            self.logger.warning("deals_failed", error=str(exc)[:200])
            stats["deals"] = {"error": str(exc)[:200]}

        # 2. FII/DII daily flow (market-level)
        try:
            stats["fiidii"] = ow.fiidii_latest()
        except Exception as exc:  # noqa: BLE001
            self.logger.warning("fiidii_failed", error=str(exc)[:200])

        # 3. prioritized watched + top-scored + rotating IN shareholding slice
        priority_syms = _priority_in_symbols(limit=20)
        batch: list[str] = list(priority_syms)
        try:
            syms = sorted(
                st.split(".")[0] for st in price_store.stored_symbols("IN")
                if not st.startswith("^")
            )
            if syms:
                cursor = int((self.get_checkpoint("shp_cursor") or {}).get("i", 0))
                rot = syms[cursor:cursor + SHAREHOLDING_SLICE]
                if not rot:
                    cursor, rot = 0, syms[:SHAREHOLDING_SLICE]
                for b in rot:
                    if b not in batch:
                        batch.append(b)
                nxt = (cursor + len(rot)) % max(len(syms), 1)
                self.checkpoint("shp_cursor", {"i": nxt})
            else:
                nxt = 0
            ok = err = 0
            for base in batch[:35]:
                if self.stop_requested:
                    break
                try:
                    r = ow.record_shareholding(base, market="IN")
                    if "error" in r:
                        err += 1
                    else:
                        ok += 1
                        ow.ownership_change_events(base, market="IN")
                        if ow.needs_shp_detail(base, market="IN"):
                            ow.record_shareholding_detail(base, market="IN")
                except Exception:  # noqa: BLE001
                    err += 1
            stats["shareholding"] = {"ok": ok, "err": err,
                                     "cursor": nxt, "universe": len(syms)}
        except Exception as exc:  # noqa: BLE001
            self.logger.warning("shareholding_failed", error=str(exc)[:200])
            stats["shareholding"] = {"error": str(exc)[:200]}

        # 4. PIT Reg-7 insider filings (cached skip) + SAST Reg-29 + SHP pledges
        try:
            from apex.intelligence import insider as ins
            stats["insider"] = ins.ingest_insider_filings(
                days=7, market="IN", max_filings=60)
        except Exception as exc:  # noqa: BLE001
            self.logger.warning("insider_failed", error=str(exc)[:200])
            stats["insider"] = {"error": str(exc)[:200]}
        try:
            from apex.intelligence import insider as ins
            stats["sast29"] = ins.ingest_sast_filings(market="IN")
        except Exception as exc:  # noqa: BLE001
            self.logger.warning("sast_failed", error=str(exc)[:200])
        try:
            from apex.intelligence import insider as ins
            pledge_targets = priority_syms[:12]
            stats["pledges"] = ins.ingest_pledge_data(
                market="IN", symbols=pledge_targets)
        except Exception as exc:  # noqa: BLE001
            self.logger.warning("pledges_failed", error=str(exc)[:200])
            stats["pledges"] = {"error": str(exc)[:200]}

        self.checkpoint("last", stats)
        self.logger.info("ownership_run", **{k: v for k, v in stats.items()
                                             if k != "fiidii"})
