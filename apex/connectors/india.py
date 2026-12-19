"""India connectors — NSE, BSE, SEBI-facing public sources.

Sources used (all free/public):
- ``nsepython`` for the NSE equity universe and corporate announcements.
- ``bseindia`` for the BSE listing universe.
- ``jugaad-data`` for NSE bhavcopy (delivery %, price-band) where needed.
- yfinance (.NS symbols) for OHLCV — already a platform dependency.

Every function degrades gracefully: a missing optional package or a network
failure returns an empty result with the error recorded, never raises into the
worker loop (workers also catch, but connectors should be polite).
"""

from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Any

import requests

from apex.connectors.base import ProviderResult, register
from apex.logging import get_logger

log = get_logger("apex.connectors.india")

HEADERS = {
    "User-Agent": "APEX-research/0.1 (contact: local research workstation)",
    "Accept": "application/json, text/html",
}


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def _optional_import(module: str) -> Any | None:
    try:
        import importlib

        return importlib.import_module(module)
    except Exception:  # noqa: BLE001
        return None


# ---------------------------------------------------------------------------
# Universe
# ---------------------------------------------------------------------------


def nse_equity_universe() -> ProviderResult:
    """NSE listed equity universe via nsepython.

    Returns list of dicts: symbol, company, industry, series.
    Falls back to the NSE equity-list JSON endpoint.
    """
    nsepython = _optional_import("nsepython")
    try:
        if nsepython is not None and hasattr(nsepython, "nse_eq"):
            rows = nsepython.nse_eq()
            out = []
            for r in rows:
                sym = str(r.get("symbol", "")).strip().upper()
                if not sym:
                    continue
                out.append(
                    {
                        "exchange": "NSE",
                        "symbol": sym,
                        "name": str(r.get("company", "")).strip(),
                        "industry": str(r.get("industry", "")).strip() or None,
                        "series": str(r.get("series", "")).strip().upper(),
                        "yfinance": f"{sym}.NS",
                    }
                )
            return ProviderResult(
                ok=True, source="nsepython.nse_eq", data=out,
                retrieved_at=_utcnow(), meta={"count": len(out)},
            )
    except Exception as exc:  # noqa: BLE001
        log.warning("nsepython_universe_failed", error=str(exc))

    # Fallback: NSE's public equity list endpoint.
    try:
        resp = requests.get(
            "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv",
            headers=HEADERS, timeout=30,
        )
        resp.raise_for_status()
        import io

        import pandas as pd

        df = pd.read_csv(io.StringIO(resp.text))
        colmap = {c.lower().strip(): c for c in df.columns}
        sym_col = colmap.get("symbol")
        name_col = colmap.get("company name") or colmap.get("companyname")
        isin_col = colmap.get("isin number") or colmap.get("isin")
        if sym_col is None:
            return ProviderResult(
                ok=False, source="nse.EQUITY_L", error="unexpected columns",
                retrieved_at=_utcnow(),
            )
        out = []
        for _, r in df.iterrows():
            sym = str(r[sym_col]).strip().upper()
            if sym:
                out.append(
                    {
                        "exchange": "NSE",
                        "symbol": sym,
                        "name": str(r.get(name_col, "")).strip() if name_col else sym,
                        "isin": str(r.get(isin_col, "")).strip().upper()
                        if isin_col else None,
                        "industry": None,
                        "series": "EQ",
                        "yfinance": f"{sym}.NS",
                    }
                )
        return ProviderResult(
            ok=True, source="nse.EQUITY_L", data=out,
            retrieved_at=_utcnow(), meta={"count": len(out)},
        )
    except Exception as exc:  # noqa: BLE001
        return ProviderResult(
            ok=False, source="nse", error=str(exc), retrieved_at=_utcnow()
        )


def bse_equity_universe() -> ProviderResult:
    """BSE listed universe via bseindia (falls back to BSE scrip list)."""
    bseindia = _optional_import("bseindia")
    try:
        if bseindia is not None and hasattr(bseindia, "Bse"):
            # bseindia's stock list endpoint coverage varies by version; treat
            # any exception as a soft failure and let the caller decide.
            ...
    except Exception:  # noqa: BLE001
        pass
    try:
        # Public BSE equity dump used by several OSS projects.
        resp = requests.get(
            "https://api.bseindia.com/BseIndiaAPI/api/ListofScripData/w?Group=&S"
            "egment=Equity&Status=Active",
            headers={
                **HEADERS,
                "Referer": "https://www.bseindia.com/",
                "Origin": "https://www.bseindia.com",
                "Accept": "application/json, text/plain, */*",
                "Accept-Language": "en-US,en;q=0.9",
            },
            timeout=30,
        )
        resp.raise_for_status()
        rows = resp.json()
        out = []
        for r in rows if isinstance(rows, list) else rows.get("Table", []):
            sym = str(r.get("SCRIP_CD", r.get("scrip_code", ""))).strip()
            name = str(r.get("ISSUER_NAME", r.get("issuer_name", ""))).strip()
            if sym:
                out.append(
                    {
                        "exchange": "BSE",
                        "symbol": sym,
                        "name": name or sym,
                        "industry": None,
                        "series": "A",
                        # Yahoo maps BSE scrip codes as TICKER.BO —
                        # bare 6-digit codes return no data
                        "yfinance": f"{sym}.BO",
                    }
                )
        return ProviderResult(
            ok=True, source="bseindia.ListofScripData", data=out,
            retrieved_at=_utcnow(), meta={"count": len(out)},
        )
    except Exception as exc:  # noqa: BLE001
        return ProviderResult(
            ok=False, source="bse", error=str(exc), retrieved_at=_utcnow()
        )


def sme_universe() -> ProviderResult:
    """NSE SME segment universe (emerging list, Emerge platform)."""
    try:
        resp = requests.get(
            "https://nsearchives.nseindia.com/content/equities/Sme_listing.csv",
            headers=HEADERS, timeout=30,
        )
        if resp.status_code != 200:
            return ProviderResult(
                ok=False, source="nse.Sme_listing",
                error=f"HTTP {resp.status_code}", retrieved_at=_utcnow(),
            )
        import io

        import pandas as pd

        df = pd.read_csv(io.StringIO(resp.text))
        out = []
        for _, r in df.iterrows():
            sym = str(r.iloc[0]).strip().upper()
            if sym:
                out.append(
                    {
                        "exchange": "NSE-SME",
                        "symbol": sym,
                        "name": str(r.iloc[1]).strip() if len(r) > 1 else sym,
                        "industry": None,
                        "series": "SM",
                        "yfinance": f"{sym}.NS",
                    }
                )
        return ProviderResult(
            ok=True, source="nse.Sme_listing", data=out,
            retrieved_at=_utcnow(), meta={"count": len(out)},
        )
    except Exception as exc:  # noqa: BLE001
        return ProviderResult(
            ok=False, source="nse.Sme_listing", error=str(exc),
            retrieved_at=_utcnow(),
        )


# ---------------------------------------------------------------------------
# Announcements / filings
# ---------------------------------------------------------------------------


def _normalize_nse_announcements(rows: Any) -> list[dict[str, Any]]:
    if not isinstance(rows, list):
        return []
    out = []
    for r in rows:
        if not isinstance(r, dict):
            continue
        out.append({
            "symbol": str(r.get("symbol", "")).upper(),
            "company": r.get("sm_name") or r.get("company") or r.get("symbol", ""),
            "headline": r.get("desc", r.get("headline", "")),
            "datetime": str(r.get("an_dt", r.get("datetime", ""))),
            "attachment": r.get("attchmntFile", r.get("attachment", "")),
            "raw": r,
        })
    return out


def nse_announcements(symbol: str | None = None, days: int = 7) -> ProviderResult:
    """Recent NSE corporate announcements via nsepython.nsefetch or cookie-warmed session."""
    from datetime import timedelta

    td = date.today().strftime("%d-%m-%Y")
    fd = (date.today() - timedelta(days=max(days, 0))).strftime("%d-%m-%Y")
    url = "https://www.nseindia.com/api/corporate-announcements?index=equities"
    if symbol:
        url += f"&symbol={symbol.upper()}&from_date={fd}&to_date={td}"
    elif days > 1:
        url += f"&from_date={fd}&to_date={td}"

    nsepython = _optional_import("nsepython")
    try:
        if nsepython is not None:
            if hasattr(nsepython, "nsefetch"):
                rows = nsepython.nsefetch(url)
                if isinstance(rows, list):
                    out = _normalize_nse_announcements(rows)
                    return ProviderResult(
                        ok=True, source="nsepython.nsefetch", data=out,
                        retrieved_at=_utcnow(), meta={"count": len(out)},
                    )
            elif hasattr(nsepython, "announcements"):
                rows = nsepython.announcements(symbol=symbol)
                if isinstance(rows, list):
                    out = _normalize_nse_announcements(rows)
                    return ProviderResult(
                        ok=True, source="nsepython.announcements", data=out,
                        retrieved_at=_utcnow(), meta={"count": len(out)},
                    )
    except Exception as exc:  # noqa: BLE001
        log.warning("nsepython_announcements_failed", error=str(exc))

    try:
        sess = requests.Session()
        sess.headers.update({
            "User-Agent": (
                "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
            ),
            "Accept": "application/json, text/plain, */*",
            "Referer": "https://www.nseindia.com/",
        })
        sess.get("https://www.nseindia.com", timeout=15)
        resp = sess.get(url, timeout=30)
        resp.raise_for_status()
        rows = resp.json()
        if not isinstance(rows, list):
            return ProviderResult(
                ok=False, source="nse.corporate-announcements",
                error=f"unexpected payload type {type(rows).__name__}",
                retrieved_at=_utcnow(),
            )
        out = _normalize_nse_announcements(rows)
        return ProviderResult(
            ok=True, source="nse.corporate-announcements", data=out,
            retrieved_at=_utcnow(), meta={"count": len(out)},
        )
    except Exception as exc:  # noqa: BLE001
        return ProviderResult(
            ok=False, source="nse.announcements", error=str(exc),
            retrieved_at=_utcnow(),
        )


def bse_corporate_actions() -> ProviderResult:
    """Recent BSE corporate announcements (dividends, splits, board meetings)."""
    try:
        resp = requests.get(
            "https://api.bseindia.com/BseIndiaAPI/api/AnnSubCategoryGetData/w"
            "?strCat=-1&strPrevDate=04%2FJan%2F2020&strScrip=&strSearch=P",
            headers={**HEADERS, "Referer": "https://www.bseindia.com/"},
            timeout=30,
        )
        resp.raise_for_status()
        return ProviderResult(
            ok=True, source="bse.announcements", data=resp.json(),
            retrieved_at=_utcnow(),
        )
    except Exception as exc:  # noqa: BLE001
        return ProviderResult(
            ok=False, source="bse.announcements", error=str(exc),
            retrieved_at=_utcnow(),
        )


def india_delivery_percent(symbol: str, trade_date: date | None = None) -> ProviderResult:
    """Delivery % for an NSE symbol via jugaad-data bhavcopy (optional dep)."""
    jugaad = _optional_import("jugaad_data")
    if jugaad is None:
        return ProviderResult(
            ok=False, source="jugaad_data",
            error="jugaad-data not installed", retrieved_at=_utcnow(),
        )
    try:
        # jugaad_data.nse.download_bhavcopy / BhavCopy
        bhav = jugaad.nse.BhavCopy(
            year=(trade_date or date.today()).year,
            month=(trade_date or date.today()).month,
        )
        df = bhav[trade_date or date.today()]
        row = df[df["TckrSymb"].astype(str).str.upper() == symbol.upper()]
        if row.empty:
            return ProviderResult(
                ok=True, source="jugaad_data.bhavcopy", data=None,
                retrieved_at=_utcnow(), meta={"note": "symbol not in bhavcopy"},
            )
        r = row.iloc[0]
        return ProviderResult(
            ok=True, source="jugaad_data.bhavcopy",
            data={
                "symbol": symbol,
                "trade_date": str(trade_date or date.today()),
                "delivery_pct": float(r.get("DelivPer", r.get("delivery_pct", 0))),
                "volume": int(r.get("TtlTradgVol", 0)),
                "close": float(r.get("ClsPric", 0)),
            },
            retrieved_at=_utcnow(),
        )
    except Exception as exc:  # noqa: BLE001
        return ProviderResult(
            ok=False, source="jugaad_data.bhavcopy", error=str(exc),
            retrieved_at=_utcnow(),
        )


class NSEAdapter:
    name = "nse"

    def health(self) -> ProviderResult:
        return nse_equity_universe()


class BSEAdapter:
    name = "bse"

    def health(self) -> ProviderResult:
        return bse_equity_universe()


register(NSEAdapter())
register(BSEAdapter())
