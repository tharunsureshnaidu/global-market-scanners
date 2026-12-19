"""Fundamental metrics — country-aware normalisation.

US: yfinance ``.info`` + financials (annual). India: yfinance ``.NS`` info +
openscreener/screener.in where available (optional deps). Rules from the spec:
- unavailable values stay ``None`` — never treated as zero.
- point-in-time care: store ``filed_at``/``retrieved_at``; the PIT backtesters
  (screener engine, GMS ``pit_*``) remain the authority for lookahead-free
  historical fundamentals — this snapshot layer is for *current* analysis.
"""

from __future__ import annotations

import os
import threading
from datetime import date, datetime, timezone
from typing import Any

from sqlalchemy import select

from apex.db import SessionLocal
from apex.logging import get_logger
from apex.models import FundamentalSnapshot, Security

log = get_logger("apex.analysis.fundamentals")

METRIC_SET = "current_v1"
_WRITE_LOCK = threading.Lock()


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _f(v: Any) -> float | None:
    try:
        if v is None:
            return None
        f = float(v)
        return f if f == f else None  # NaN guard
    except (TypeError, ValueError):
        return None


def extract_metrics(info: dict[str, Any]) -> dict[str, float | None]:
    """Normalise yfinance ``info`` into APEX metric names (both markets)."""
    g = lambda *keys: next(  # noqa: E731
        (info[k] for k in keys if info.get(k) is not None), None
    )
    return {
        "market_cap": _f(g("marketCap", "market_cap")),
        "pe_ratio": _f(g("trailingPE", "pe_ratio", "PERatio")),
        "forward_pe": _f(g("forwardPE", "forward_pe")),
        "ps_ratio": _f(g("priceToSalesTrailing12Months", "ps_ratio")),
        "pb_ratio": _f(g("priceToBook", "pb_ratio", "price_book")),
        "ev_ebitda": _f(g("enterpriseToEbitda", "ev_ebitda")),
        "ev_revenue": _f(g("enterpriseToRevenue", "ev_revenue")),
        "roe": _f(g("returnOnEquity", "roe")),
        "roce": _f(g("roce")),
        "roa": _f(g("returnOnAssets", "roa")),
        "book_value": _f(g("bookValue", "book_value")),
        "profit_margin": _f(g("profitMargins", "profit_margin")),
        "operating_margin": _f(g("operatingMargins", "operating_margin")),
        "gross_margin": _f(g("grossMargins", "gross_margin")),
        "revenue_growth": _f(g("revenueGrowth", "revenue_growth")),
        "earnings_growth": _f(g("earningsGrowth", "earnings_growth")),
        "debt_equity": _f(g("debtToEquity", "debt_equity")),
        "current_ratio": _f(g("currentRatio", "current_ratio")),
        "quick_ratio": _f(g("quickRatio", "quick_ratio")),
        "fcf": _f(g("freeCashflow", "free_cash_flow")),
        "operating_cashflow": _f(g("operatingCashflow", "operating_cashflow")),
        "total_cash": _f(g("totalCash", "total_cash")),
        "total_debt": _f(g("totalDebt", "total_debt")),
        "ebitda": _f(g("ebitda")),
        "dividend_yield": _f(g("dividendYield", "dividend_yield")),
        "beta": _f(g("beta")),
        "trailing_eps": _f(g("trailingEps", "eps")),
        "forward_eps": _f(g("forwardEps", "forward_eps")),
        "revenue_ttm": _f(g("totalRevenue", "revenue_ttm")),
        "net_income_ttm": _f(g("netIncomeToCommon", "net_income_ttm")),
        "shares_outstanding": _f(g("sharesOutstanding", "impliedSharesOutstanding")),
        "fifty_two_week_high": _f(g("fiftyTwoWeekHigh", "52_week_high")),
        "fifty_two_week_low": _f(g("fiftyTwoWeekLow", "52_week_low")),
        "average_volume": _f(g("averageVolume", "avg_volume")),
        "short_pct_float": _f(g("shortPercentOfFloat", "short_pct_float")),
        "institution_ownership": _f(
            g("heldPercentInstitutions", "institutionalOwnership")
        ),
    }


def compute_quality_flags(m: dict[str, float | None]) -> dict[str, Any]:
    """Deterministic red-flag / quality checks over a metric dict."""
    flags: dict[str, Any] = {"red_flags": [], "positives": []}

    def add(flag: str, kind: str) -> None:
        flags["red_flags" if kind == "red" else "positives"].append(flag)

    if (m.get("debt_equity") or 0) > 2.0:
        add(f"high_leverage D/E={m['debt_equity']:.1f}", "red")
    if (m.get("current_ratio") or 99) < 1.0:
        add(f"weak_liquidity current={m['current_ratio']}", "red")
    if (m.get("profit_margin") or 0) < 0 and (m.get("revenue_growth") or 0) <= 0:
        add("loss_making_no_growth", "red")
    if (m.get("fcf") is not None and m.get("net_income_ttm") is not None
            and m["net_income_ttm"] and m["fcf"] < 0
            and m["net_income_ttm"] > 0):
        add("profit_without_fcf", "red")
    if (m.get("roe") or 0) > 0.25:
        add(f"high_roe {m['roe']:.0%}", "green")
    if (m.get("revenue_growth") or 0) > 0.2:
        add(f"strong_growth {m['revenue_growth']:.0%}", "green")
    if (m.get("debt_equity") or 99) < 0.5:
        add("net_cash_or_low_debt", "green")
    if (m.get("operating_margin") or 0) > 0.2:
        add("strong_margins", "green")
    return flags


def snapshot_security(sec: Security) -> FundamentalSnapshot | None:
    """Pull current fundamentals for one security and persist a snapshot."""
    yf_symbol = sec.yf_symbol
    if not yf_symbol:
        return None
    info: dict[str, Any] = {}
    try:
        import yfinance as yf

        info = yf.Ticker(yf_symbol).info or {}
    except Exception as exc:  # noqa: BLE001
        log.warning("fundamentals_fetch_failed", symbol=yf_symbol, error=str(exc))

    metrics = extract_metrics(info)
    source = "yfinance.info" if info else ""
    sector = info.get("sector")
    industry = info.get("industry")

    # Enrich Indian stocks via Screener.in when yfinance omits core ratios/ROCE
    if (
        sec.country == "IN"
        and not os.environ.get("PYTEST_CURRENT_TEST")
        and any(metrics.get(k) is None for k in ("pe_ratio", "roe", "market_cap", "roce"))
    ):
        try:
            from apex.connectors.shareholding_detail import screener_fundamentals

            sr = screener_fundamentals(sec.symbol)
            if sr.ok and isinstance(sr.data, dict):
                for k in ("market_cap", "pe_ratio", "book_value", "dividend_yield", "roce", "roe"):
                    if metrics.get(k) is None and sr.data.get(k) is not None:
                        metrics[k] = _f(sr.data.get(k))
                if not sector and sr.data.get("sector"):
                    sector = str(sr.data["sector"])[:120]
                if not industry and sr.data.get("industry"):
                    industry = str(sr.data["industry"])[:120]
                source = f"{source}|screener.in" if source else "screener.in"
        except Exception:  # noqa: BLE001
            pass

    if not any(v is not None for v in metrics.values()):
        return None

    flags = compute_quality_flags(metrics)
    metrics["_flags"] = flags  # type: ignore[assignment]

    # Reuse US insider/institutional % cleanly when yfinance.info already ran
    if sec.country == "US" and info and not os.environ.get("PYTEST_CURRENT_TEST"):
        try:
            from apex.intelligence.ownership import record_us_ownership

            record_us_ownership(sec.symbol, info, market="US")
        except Exception:  # noqa: BLE001
            pass

    today = date.today()
    with _WRITE_LOCK, SessionLocal() as s:
        sec_row = s.get(Security, sec.security_id)
        if sec_row is not None:
            if sector and not sec_row.sector:
                sec_row.sector = str(sector)[:120]
            if industry and not sec_row.industry:
                sec_row.industry = str(industry)[:120]

        # Unique key is (security_id, period_end, metric_set); period_end is
        # the retrieval date for current_v1 snapshots, so a same-day rerun
        # must update in place rather than violate the constraint.
        snap = s.execute(
            select(FundamentalSnapshot).where(
                FundamentalSnapshot.security_id == sec.security_id,
                FundamentalSnapshot.period_end == today,
                FundamentalSnapshot.metric_set == METRIC_SET,
            )
        ).scalar_one_or_none()
        payload = {k: v for k, v in metrics.items() if not k.startswith("_")} \
            | {"flags": flags}
        now_ts = _utcnow()
        if snap is None:
            snap = FundamentalSnapshot(
                security_id=sec.security_id,
                period_end=today,
                filed_at=now_ts,
                metric_set=METRIC_SET,
                metrics=payload,
                source=source or "yfinance.info",
                retrieved_at=now_ts,
            )
            s.add(snap)
        else:
            snap.metrics = payload
            snap.source = source or snap.source
            if snap.filed_at is None:
                snap.filed_at = now_ts
            snap.retrieved_at = now_ts
        s.commit()
        return snap


def latest_snapshot(security_id: str) -> dict[str, Any] | None:
    with SessionLocal() as s:
        row = s.execute(
            select(FundamentalSnapshot)
            .where(FundamentalSnapshot.security_id == security_id)
            .order_by(FundamentalSnapshot.retrieved_at.desc())
            .limit(1)
        ).scalar_one_or_none()
        return dict(row.metrics) if row else None
