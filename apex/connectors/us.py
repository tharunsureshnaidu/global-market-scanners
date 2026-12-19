"""US connectors — SEC EDGAR, NYSE/NASDAQ via yfinance.

Sources (all free/public):
- SEC EDGAR ``company_tickers.json`` — the full SEC-registered filer universe
  (~10k entities) with CIK + ticker + name. This is the closest free thing to
  a complete US listed universe.
- SEC EDGAR ``submissions`` API — per-company filing index (10-K, 10-Q, 8-K,
  forms 3/4/5, 13D/13G). Requires a descriptive User-Agent (SEC fair-access).
- yfinance — OHLCV, fundamentals, options chains, news.

Rate-limit discipline: EDGAR asks for <=10 req/s with a declared UA; we use a
conservative default and let callers batch.
"""

from __future__ import annotations

import time
from datetime import date, datetime, timezone
from typing import Any

import requests

from apex.connectors.base import ProviderResult, register
from apex.config import SETTINGS
from apex.logging import get_logger

log = get_logger("apex.connectors.us")

EDGAR_BASE = "https://data.sec.gov"
# company_tickers.json lives on www.sec.gov; submissions API is on data.sec.gov
EDGAR_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
import os as _os

_DEFAULT_SEC_UA = "APEX research workstation admin@example.com"
_CFG_SEC_UA = _os.environ.get("APEX_SEC_USER_AGENT", "").strip()
if not _CFG_SEC_UA or _CFG_SEC_UA == "Your Name you@example.com":
    _CFG_SEC_UA = _DEFAULT_SEC_UA

EDGAR_HEADERS = {
    # SEC fair-access policy requires a declared UA with a real-looking
    # contact; "localhost" UAs are rejected with 403.
    "User-Agent": _CFG_SEC_UA,
    "Accept-Encoding": "gzip, deflate",
}


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Universe
# ---------------------------------------------------------------------------


def edgar_company_tickers() -> ProviderResult:
    """Full SEC filer universe: {CIK, ticker, title} for ~10k entities."""
    try:
        resp = requests.get(
            EDGAR_TICKERS_URL,
            headers=EDGAR_HEADERS, timeout=30,
        )
        resp.raise_for_status()
        raw = resp.json()
        out = []
        for v in raw.values():
            ticker = str(v.get("ticker", "")).strip().upper()
            if not ticker:
                continue
            out.append(
                {
                    "cik": str(v.get("cik_str", "")).zfill(10),
                    "ticker": ticker,
                    "name": str(v.get("title", "")).strip(),
                    "exchange": None,  # resolved later via yfinance/ticker map
                    "yfinance": ticker,
                }
            )
        return ProviderResult(
            ok=True, source="sec.edgar.company_tickers", data=out,
            retrieved_at=_utcnow(), meta={"count": len(out)},
        )
    except Exception as exc:  # noqa: BLE001
        return ProviderResult(
            ok=False, source="sec.edgar", error=str(exc), retrieved_at=_utcnow()
        )


def edgar_submissions(cik: str) -> ProviderResult:
    """Filing index for one CIK (recent filings, no full text)."""
    cik10 = str(cik).zfill(10)
    try:
        resp = requests.get(
            f"{EDGAR_BASE}/submissions/CIK{cik10}.json",
            headers=EDGAR_HEADERS, timeout=30,
        )
        resp.raise_for_status()
        payload = resp.json()
        recent = payload.get("filings", {}).get("recent", {})
        filings = []
        forms = recent.get("form", [])
        for i, form in enumerate(forms):
            filings.append(
                {
                    "form": form,
                    "filing_date": recent.get("filingDate", [None])[i]
                    if i < len(recent.get("filingDate", [])) else None,
                    "report_date": recent.get("reportDate", [None])[i]
                    if i < len(recent.get("reportDate", [])) else None,
                    "accession": recent.get("accessionNumber", [None])[i]
                    if i < len(recent.get("accessionNumber", [])) else None,
                    "primary_doc": recent.get("primaryDocument", [None])[i]
                    if i < len(recent.get("primaryDocument", [])) else None,
                }
            )
        return ProviderResult(
            ok=True, source="sec.edgar.submissions", data=filings,
            retrieved_at=_utcnow(), meta={"count": len(filings)},
        )
    except Exception as exc:  # noqa: BLE001
        return ProviderResult(
            ok=False, source="sec.edgar.submissions", error=str(exc),
            retrieved_at=_utcnow(),
        )


def edgar_full_text_search(query: str, forms: str = "8-K", days: int = 7) -> ProviderResult:
    """EDGAR full-text search (efts.sec.gov) for material events."""
    try:
        from datetime import timedelta

        end = date.today()
        start = end - timedelta(days=days)
        resp = requests.get(
            "https://efts.sec.gov/LATEST/search-index",
            params={
                "q": query,
                "dateRange": "custom",
                "startdt": start.isoformat(),
                "enddt": end.isoformat(),
                "forms": forms,
            },
            headers=EDGAR_HEADERS, timeout=30,
        )
        # efts endpoint shape varies; treat non-200 as soft failure.
        if resp.status_code != 200:
            return ProviderResult(
                ok=False, source="sec.efts", error=f"HTTP {resp.status_code}",
                retrieved_at=_utcnow(),
            )
        return ProviderResult(
            ok=True, source="sec.efts", data=resp.json(),
            retrieved_at=_utcnow(),
        )
    except Exception as exc:  # noqa: BLE001
        return ProviderResult(
            ok=False, source="sec.efts", error=str(exc), retrieved_at=_utcnow()
        )


# ---------------------------------------------------------------------------
# yfinance-backed US data (universe enrichment, prices, fundamentals)
# ---------------------------------------------------------------------------


def yf_ticker_info(symbol: str) -> ProviderResult:
    """Company/sector/exchange metadata for one US ticker via yfinance."""
    try:
        import yfinance as yf

        t = yf.Ticker(symbol)
        info = t.info or {}
        return ProviderResult(
            ok=True, source="yfinance.info",
            data={
                "symbol": symbol,
                "name": info.get("longName") or info.get("shortName"),
                "sector": info.get("sector"),
                "industry": info.get("industry"),
                "exchange": info.get("exchange"),
                "quote_type": info.get("quoteType"),
                "isin": info.get("isin"),
                "country": info.get("country"),
                "market_cap": info.get("marketCap"),
                "currency": info.get("currency", "USD"),
            },
            retrieved_at=_utcnow(),
        )
    except Exception as exc:  # noqa: BLE001
        return ProviderResult(
            ok=False, source="yfinance.info", error=str(exc),
            retrieved_at=_utcnow(),
        )


def yf_ohlcv(symbol: str, period: str = "6mo") -> ProviderResult:
    """Daily OHLCV for one symbol. ``period`` like '6mo', '1y', 'max'."""
    try:
        from apex.analysis.prices import download_yf

        df = download_yf(
            symbol, period=period, interval="1d", auto_adjust=True,
            progress=False,
        )
        if df is None or df.empty:
            return ProviderResult(
                ok=True, source="yfinance.ohlcv", data=None,
                retrieved_at=_utcnow(), meta={"note": "empty"},
            )
        # Flatten multiindex columns yfinance sometimes returns.
        if isinstance(df.columns, __import__("pandas").MultiIndex):
            df.columns = df.columns.get_level_values(0)
        return ProviderResult(
            ok=True, source="yfinance.ohlcv", data=df,
            retrieved_at=_utcnow(), meta={"rows": len(df)},
        )
    except Exception as exc:  # noqa: BLE001
        return ProviderResult(
            ok=False, source="yfinance.ohlcv", error=str(exc),
            retrieved_at=_utcnow(),
        )


class EDGARAdapter:
    name = "sec_edgar"

    def health(self) -> ProviderResult:
        return edgar_company_tickers()


class YFinanceUSAdapter:
    name = "yfinance_us"

    def health(self) -> ProviderResult:
        return yf_ticker_info("SPY")


register(EDGARAdapter())
register(YFinanceUSAdapter())
