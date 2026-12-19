"""Prediction tasks — the six distinct targets (directive §4).

Each task is a *label builder*: given a returns panel and optional
benchmark series, produce ``(dates, symbols, y)`` aligned with feature
rows. Tasks are never mixed — each gets its own model, metrics, and
registry entry.

- ``task_a_rank``     — cross-sectional percentile of forward excess
                        return (regression on [0,1] or ranking labels)
- ``task_b_return``   — forward h-day simple return (regression;
                        horizons configurable: 5/10/20/60/120 sessions)
- ``task_c_outperform`` — P(fwd_ret > benchmark fwd_ret) binary
- ``task_d_downside`` — P(fwd_ret < 0) + expected shortfall regression
- ``task_e_trend``    — trend persistence: sign of fwd 20d return agrees
                        with trailing 60d momentum (binary), plus vol
                        expansion/contraction label
- ``task_f_event``    — abnormal return around event dates (needs an
                        events frame; supplied by caller)

All labels are forward-looking *from the feature bar's next session* —
the same no-lookahead contract as the feature store.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

HORIZONS = {"5d": 5, "10d": 10, "20d": 20, "60d": 60, "120d": 120}


def forward_returns(
    close_panel: pd.DataFrame, horizon: int,
) -> pd.DataFrame:
    """Forward h-session simple return per (date, symbol).

    ``close_panel``: index=dates, columns=symbols. Value at (t, s) is the
    return from close[t] to close[t+horizon] — i.e. entering at the close
    of the signal bar. NaN where the horizon isn't fully observed.
    """
    return close_panel.shift(-horizon) / close_panel - 1.0


def task_b_return(
    close_panel: pd.DataFrame, horizon: str = "20d",
) -> pd.Series:
    """Task B label: forward return. Returns a Series indexed by
    (date, symbol) MultiIndex for merging onto feature rows."""
    h = HORIZONS.get(horizon, int(horizon.rstrip("d"))
                     if str(horizon).endswith("d") else int(horizon))
    fwd = forward_returns(close_panel, h)
    long = fwd.stack().rename("y")
    long.index.names = ["date", "symbol"]
    return long


def task_c_outperform(
    close_panel: pd.DataFrame,
    bench_close: pd.Series,
    horizon: str = "20d",
) -> pd.Series:
    """Task C label: 1 if stock's forward return beats the benchmark's."""
    stock_fwd = forward_returns(close_panel, _hz(horizon))
    bench_fwd = bench_close.shift(-_hz(horizon)) / bench_close - 1.0
    # align benchmark fwd to stock panel dates
    bench_aligned = bench_fwd.reindex(stock_fwd.index)
    out = stock_fwd.gt(bench_aligned, axis=0).astype(float)
    out = out.where(stock_fwd.notna()).where(bench_aligned.notna(), axis=0)
    long = out.stack().rename("y")
    long.index.names = ["date", "symbol"]
    long = long.dropna()
    return long


def task_d_downside(
    close_panel: pd.DataFrame, horizon: str = "20d",
) -> dict[str, pd.Series]:
    """Task D labels: P(negative) binary + expected shortfall magnitude.

    Returns ``{"p_neg": Series, "shortfall": Series}`` — two separate
    targets (never merged into one score)."""
    fwd = forward_returns(close_panel, _hz(horizon))
    p_neg = (fwd < 0).astype(float).stack().rename("p_neg")
    p_neg.index.names = ["date", "symbol"]
    shortfall = fwd.clip(upper=0).stack().rename("shortfall")
    shortfall.index.names = ["date", "symbol"]
    return {"p_neg": p_neg.dropna(), "shortfall": shortfall.dropna()}


def task_e_trend(
    close_panel: pd.DataFrame,
    *,
    mom_lookback: int = 60,
    fwd_horizon: int = 20,
) -> pd.Series:
    """Task E label: 1 if next ``fwd_horizon`` return continues the
    trailing ``mom_lookback`` momentum sign (persistence), 0 otherwise.
    NaN where either leg is undefined."""
    mom = close_panel / close_panel.shift(mom_lookback) - 1.0
    fwd = forward_returns(close_panel, fwd_horizon)
    label = ((mom > 0) & (fwd > 0)) | ((mom < 0) & (fwd < 0))
    label = label.astype(float).where(mom.notna() & fwd.notna())
    long = label.stack().rename("y")
    long.index.names = ["date", "symbol"]
    return long.dropna()


def task_a_rank(
    close_panel: pd.DataFrame,
    bench_close: pd.Series,
    horizon: str = "20d",
) -> pd.Series:
    """Task A label: cross-sectional percentile rank of forward *excess*
    return vs benchmark, per date, in [0,1]. Higher = more attractive."""
    h = _hz(horizon)
    stock_fwd = forward_returns(close_panel, h)
    bench_fwd = (bench_close.shift(-h) / bench_close - 1.0)
    bench_aligned = bench_fwd.reindex(stock_fwd.index).ffill()
    excess = stock_fwd.sub(bench_aligned, axis=0)
    rank = excess.rank(axis=1, pct=True)
    long = rank.stack().rename("y")
    long.index.names = ["date", "symbol"]
    return long.dropna()


def task_f_event(
    close_panel: pd.DataFrame,
    event_dates: dict[str, list[str]],
    *,
    pre: int = 5,
    post: int = 5,
) -> pd.Series:
    """Task F label: abnormal return around event dates.

    ``event_dates``: {symbol: [YYYY-MM-DD,...]}. Label = stock return
    minus equal-weight universe return over [event-pre, event+post].
    Rows indexed by (event_date, symbol).
    """
    idx = close_panel.index
    mkt = close_panel.pct_change().mean(axis=1)  # equal-weight daily ret
    records = []
    for sym, dates in event_dates.items():
        if sym not in close_panel.columns:
            continue
        s = close_panel[sym]
        for d in dates:
            try:
                pos = idx.get_loc(pd.Timestamp(d))
            except KeyError:
                continue
            lo, hi = max(0, pos - pre), min(len(idx) - 1, pos + post)
            if hi <= lo:
                continue
            stock_ret = s.iloc[hi] / s.iloc[lo] - 1.0
            mkt_ret = (1 + mkt.iloc[lo + 1:hi + 1]).prod() - 1.0
            records.append({"date": idx[pos], "symbol": sym,
                            "y": float(stock_ret - mkt_ret)})
    if not records:
        return pd.Series(dtype=float,
                         index=pd.MultiIndex.from_arrays(
                             [[], []], names=["date", "symbol"]))
    out = pd.Series(
        [r["y"] for r in records],
        index=pd.MultiIndex.from_arrays(
            [[r["date"] for r in records],
             [r["symbol"] for r in records]],
            names=["date", "symbol"]))
    return out


def _hz(horizon: Any) -> int:
    if isinstance(horizon, int):
        return horizon
    s = str(horizon).lower()
    if s.endswith("d") and s[:-1].isdigit():
        return int(s[:-1])
    if s in HORIZONS:
        return HORIZONS[s]
    return int(s)


TASKS = {
    "A_rank": {"builder": task_a_rank, "kind": "regression",
               "target": "cross_sectional_excess_return_pctile"},
    "B_return": {"builder": task_b_return, "kind": "regression",
                 "target": "forward_return",
                 "horizons": list(HORIZONS)},
    "C_outperform": {"builder": task_c_outperform, "kind": "binary",
                     "target": "P(fwd_ret > benchmark)",
                     "horizons": list(HORIZONS)},
    "D_downside": {"builder": task_d_downside, "kind": "binary+regression",
                   "target": "P(neg) + expected_shortfall",
                   "horizons": list(HORIZONS)},
    "E_trend": {"builder": task_e_trend, "kind": "binary",
                "target": "momentum_persistence"},
    "F_event": {"builder": task_f_event, "kind": "regression",
                "target": "abnormal_return_around_event"},
}


__all__ = [
    "HORIZONS", "forward_returns", "task_a_rank", "task_b_return",
    "task_c_outperform", "task_d_downside", "task_e_trend",
    "task_f_event", "TASKS",
]
