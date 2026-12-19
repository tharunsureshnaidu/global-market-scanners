"""Market regime engine — India & US.

Classifies each market into Regime using index trend, breadth proxy, realized
volatility and (when available) macro. Deterministic rules, documented
thresholds — regime history is stored so strategy/prediction evaluation can be
segmented later. Not a trading signal by itself.
"""

from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import select

from apex.analysis import prices as price_store
from apex.analysis.technical import sma
from apex.db import SessionLocal
from apex.logging import get_logger
from apex.models import Regime, RegimeHistory

log = get_logger("apex.analysis.regime")

# Benchmark symbols per market (yfinance).
BENCHMARKS = {"IN": "^NSEI", "US": "SPY"}
BREADTH_PROXY = {"IN": "NIFTY Bank"}  # placeholder; breadth via sector ETFs later


def classify(market: str, bench_df: pd.DataFrame) -> dict[str, Any]:
    """Return {regime, confidence, metrics} for one market on latest bar."""
    if bench_df is None or len(bench_df) < 210:
        return {"regime": Regime.SIDEWAYS, "confidence": 0.0,
                "metrics": {"note": "insufficient history"}}

    close = bench_df["close"]
    last = float(close.iloc[-1])
    sma50 = float(sma(close, 50).iloc[-1])
    sma200 = float(sma(close, 200).iloc[-1])
    ret_21 = float(close.iloc[-1] / close.iloc[-22] - 1) if len(close) > 22 else 0.0
    ret_63 = float(close.iloc[-1] / close.iloc[-64] - 1) if len(close) > 64 else 0.0
    vol21 = float(close.pct_change().tail(21).std() * np.sqrt(252))
    vol126 = float(close.pct_change().tail(126).std() * np.sqrt(252))
    vol_ratio = vol21 / vol126 if vol126 else 1.0

    metrics = {
        "last": last, "sma50": sma50, "sma200": sma200,
        "ret_21d": ret_21, "ret_63d": ret_63,
        "vol21": vol21, "vol126": vol126, "vol_ratio": vol_ratio,
    }

    # Rules (documented, conservative ordering):
    # panic: deep drawdown + vol spike; bear: below sma200 & weak momentum;
    # strong_bull: above sma200, above sma50, positive momentum, calm vol;
    # high_vol: vol ratio elevated regardless of trend;
    # weak_bull / sideways otherwise.
    drawdown = last / float(close.tail(252).max()) - 1
    if drawdown < -0.18 and vol_ratio > 1.4:
        regime, conf = Regime.PANIC, 0.8
    elif last < sma200 and ret_63 < -0.05:
        regime, conf = Regime.BEAR, 0.75
    elif vol_ratio > 1.6:
        regime, conf = Regime.HIGH_VOL, 0.7
    elif last > sma200 and last > sma50 and ret_21 > 0.02 and ret_63 > 0.05 \
            and vol_ratio < 1.3:
        regime, conf = Regime.STRONG_BULL, 0.8
    elif last > sma200 and ret_63 > 0:
        regime, conf = Regime.WEAK_BULL, 0.65
    elif abs(ret_63) < 0.03:
        regime, conf = Regime.SIDEWAYS, 0.7
    else:
        regime, conf = Regime.WEAK_BULL, 0.5

    return {"regime": regime, "confidence": conf, "metrics": metrics}


def current_regime(market: str) -> dict[str, Any]:
    """Classify using the price store's benchmark bars (fallback: fresh fetch)."""
    sym = BENCHMARKS[market]
    df = price_store.load(market, sym)
    if df.empty:
        df = price_store.fetch_yf(sym, period="2y")
    result = classify(market, df)
    result["metrics"]["benchmark"] = sym
    result["metrics"]["price_as_of"] = df["date"].iloc[-1].date().isoformat() if not df.empty else None
    return result


def record_regime(market: str, as_of: date | None = None) -> RegimeHistory:
    res = current_regime(market)
    as_of = as_of or date.today()
    with SessionLocal() as s:
        row = s.execute(
            select(RegimeHistory).where(
                RegimeHistory.market == market, RegimeHistory.as_of == as_of
            )
        ).scalar_one_or_none()
        if row is None:
            row = RegimeHistory(market=market, as_of=as_of)
            s.add(row)
        row.regime = res["regime"]
        row.confidence = res["confidence"]
        row.metrics = res["metrics"]
        s.commit()
        return row
