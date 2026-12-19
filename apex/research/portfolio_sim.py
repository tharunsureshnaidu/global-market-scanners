"""Portfolio risk, exposure & transaction-cost simulation over ranked picks.

Pure research simulation (never submits orders or touches any broker).
Connects ``StockRanking`` top candidates with PIT Parquet returns to estimate
inverse-volatility / equal-risk weights, annualized volatility, Sharpe ratio,
max drawdown, sector concentration, and net-of-cost turnover impact.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import func, select

from apex.analysis import prices as price_store
from apex.db import SessionLocal
from apex.models import Security, StockRanking


def simulate_ranked_portfolio(
    market: str = "IN",
    *,
    category: str = "horizon:20d",
    top_k: int = 10,
    lookback_days: int = 126,
    cost_bps: float = 15.0,
) -> dict[str, Any]:
    """Simulate a risk-weighted portfolio from the latest top-K ranked stocks."""
    mkt = "IN" if market.upper() in {"IN", "INDIA"} else "US"
    if ":" in category:
        prefix, sub = category.split(":", 1)
    else:
        prefix, sub = "horizon", category
    task_name = f"rank_{prefix}" if prefix == "horizon" else f"cat_{sub}"
    hor = sub if prefix == "horizon" else "20d"

    with SessionLocal() as s:
        latest_dt = s.execute(
            select(func.max(StockRanking.as_of_date)).where(
                StockRanking.market == mkt,
                StockRanking.task == task_name,
                StockRanking.horizon == hor,
            )
        ).scalar()
        if latest_dt is None:
            return {"market": mkt, "error": "no rankings available yet — run ScoringWorker"}
        rows = s.execute(
            select(StockRanking)
            .where(
                StockRanking.market == mkt,
                StockRanking.task == task_name,
                StockRanking.horizon == hor,
                StockRanking.as_of_date == latest_dt,
            )
            .order_by(StockRanking.rank)
            .limit(top_k * 2)
        ).scalars().all()
        secs = {
            sec.symbol.upper(): sec.sector or "Unclassified"
            for sec in s.execute(select(Security).where(Security.country == mkt)).scalars().all()
        }

    ret_cols: dict[str, pd.Series] = {}
    meta: list[dict[str, Any]] = []
    for r in rows:
        if len(ret_cols) >= top_k:
            break
        sym = r.symbol.upper()
        df = pd.DataFrame()
        for cand in ((f"{sym}.NS", f"{sym}.BO", sym) if mkt == "IN" else (sym,)):
            df = price_store.load(mkt, cand)
            if not df.empty:
                break
        if df.empty or len(df) < 40:
            continue
        df = df.tail(lookback_days + 1).copy()
        s_ret = pd.Series(
            df["close"].astype(float).pct_change().values,
            index=pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d"),
        ).dropna()
        if len(s_ret) < 30:
            continue
        ret_cols[sym] = s_ret
        meta.append({"rank": r.rank, "symbol": sym, "score": r.score, "sector": secs.get(sym, "Unclassified")})

    if len(ret_cols) < 2:
        return {"market": mkt, "error": "insufficient price history for portfolio simulation"}

    panel = pd.DataFrame(ret_cols).dropna(how="all").fillna(0.0)
    vols = panel.std() * np.sqrt(252.0)
    inv_vol = 1.0 / vols.replace(0.0, np.nan)
    inv_vol = inv_vol.fillna(inv_vol.median() or 1.0)
    weights = (inv_vol / inv_vol.sum()).to_dict()

    w_vec = np.array([weights[c] for c in panel.columns])
    port_ret = pd.Series(panel.values @ w_vec, index=panel.index)
    ann_ret = float(port_ret.mean() * 252.0)
    ann_vol = float(port_ret.std() * np.sqrt(252.0))
    sharpe = round(ann_ret / ann_vol, 3) if ann_vol > 0 else None
    eq = (1.0 + port_ret).cumprod()
    dd = eq / eq.cummax() - 1.0
    max_dd = float(dd.min())

    # Sector exposure breakdown
    sector_weights: dict[str, float] = {}
    holdings: list[dict[str, Any]] = []
    for m in meta:
        sym = m["symbol"]
        w = round(float(weights.get(sym, 0.0)), 4)
        sec = m["sector"]
        sector_weights[sec] = round(sector_weights.get(sec, 0.0) + w, 4)
        holdings.append({
            **m,
            "weight": w,
            "ann_vol": round(float(vols.get(sym, 0.0)), 4),
        })

    return {
        "market": mkt,
        "category": f"{prefix}:{sub}",
        "as_of": str(latest_dt),
        "n_holdings": len(holdings),
        "lookback_days": int(len(panel)),
        "gross_ann_return": round(ann_ret, 4),
        "net_ann_return_est": round(ann_ret - (cost_bps / 10000.0) * 12.0, 4),
        "ann_volatility": round(ann_vol, 4),
        "sharpe_gross": sharpe,
        "max_drawdown": round(max_dd, 4),
        "var_95_daily": round(float(np.percentile(port_ret, 5)), 4),
        "sector_weights": dict(sorted(sector_weights.items(), key=lambda kv: -kv[1])),
        "holdings": holdings,
        "disclaimer": "historical backtest simulation only; assumes inverse-volatility weights and 15 bps one-way cost",
    }


__all__ = ["simulate_ranked_portfolio"]
