"""Macro connectors — FRED, RBI, yfinance proxies.

Free public macro series used by the sector/macro worker and the regime
engine. Everything is best-effort: missing series are recorded, not fatal.
"""

from __future__ import annotations

from datetime import datetime, timezone

import requests

from apex.connectors.base import ProviderResult
from apex.logging import get_logger

log = get_logger("apex.connectors.macro")

FRED_BASE = "https://fred.stlouisfed.org/graph/fredgraph.csv"
FRED_HEADERS = {"User-Agent": "APEX research workstation"}

# Core series the regime/scoring layers care about.
SERIES = {
    "US": {
        "DGS10": "us_10y_yield",
        "VIXCLS": "us_vix",
        "DTWEXBGS": "usd_broad_index",
        "DCOILWTICO": "wti_crude",
        "DEXUSEU": "eur_usd",
        "UNRATE": "us_unemployment",
        "CPIAUCSL": "us_cpi",
    },
    "IN": {
        # FRED carries a few India series; RBI/WB fill the rest elsewhere.
        "DEXINUS": "usd_inr",
        "INDRECLPMINMEI": "india_repo",  # repo rate, monthly-ish
        "INDCPIALLMINMEI": "india_cpi",
    },
}


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def fred_series(series_id: str, market: str = "US") -> ProviderResult:
    """Fetch one FRED series as CSV -> list of {date, value}."""
    try:
        resp = requests.get(
            FRED_BASE,
            params={"id": series_id, "cosd": "2015-01-01"},
            headers=FRED_HEADERS,
            timeout=10,
        )
        resp.raise_for_status()
        import io

        import pandas as pd

        df = pd.read_csv(io.StringIO(resp.text))
        df.columns = [c.strip() for c in df.columns]
        val_col = df.columns[-1]
        df["date"] = pd.to_datetime(df.iloc[:, 0])
        df[val_col] = pd.to_numeric(df[val_col], errors="coerce")
        rows = [
            {"date": str(r.date.date()), "value": None if pd.isna(r[val_col]) else float(r[val_col])}
            for r in df.itertuples()
        ]
        return ProviderResult(
            ok=True, source=f"fred.{series_id}", data=rows,
            retrieved_at=_utcnow(), meta={"count": len(rows)},
        )
    except Exception as exc:  # noqa: BLE001
        return ProviderResult(
            ok=False, source=f"fred.{series_id}", error=str(exc),
            retrieved_at=_utcnow(),
        )


def fetch_all_macro() -> dict[str, ProviderResult]:
    """Fetch every configured series; returns {name: ProviderResult}."""
    out: dict[str, ProviderResult] = {}
    for market, series_map in SERIES.items():
        for sid, label in series_map.items():
            res = fred_series(sid, market)
            res.meta["label"] = label
            res.meta["market"] = market
            out[label] = res
    return out


class MacroAdapter:
    name = "macro_fred"

    def health(self) -> ProviderResult:
        return fred_series("VIXCLS")
