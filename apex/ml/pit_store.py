"""Point-in-time (PIT) Parquet + Polars + DuckDB analytical feature store.

Separates large analytical feature panels from SQLite operational tables:
- Reads OHLCV parquets from ``data/prices/{market}/*.parquet``
- Computes causal rolling price/momentum/volatility/liquidity factors
- Materializes versioned panels to ``data/features/{market}_panel_v{ver}.parquet``
- Queries latest cross-sections & coverage metrics via DuckDB in milliseconds
"""
from __future__ import annotations

import hashlib
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import polars as pl

from apex.config import SETTINGS
from apex.ml.contracts import FEATURE_SET_VERSION, feature_set_version

FEATURE_SCHEMA_VERSION = f"{FEATURE_SET_VERSION}.pit1"


def _feature_dir() -> Path:
    d = SETTINGS.data_dir / "features"
    d.mkdir(parents=True, exist_ok=True)
    return d


def panel_path(market: str) -> Path:
    mkt = "IN" if market.upper() in {"IN", "INDIA"} else "US"
    return _feature_dir() / f"{mkt}_panel_v{FEATURE_SET_VERSION}.parquet"


def _compute_symbol_features(df: pd.DataFrame, symbol: str) -> pd.DataFrame | None:
    if df is None or len(df) < 65 or "close" not in df.columns:
        return None
    f = df.sort_values("date").drop_duplicates(subset=["date"]).copy()
    f["date"] = pd.to_datetime(f["date"]).dt.strftime("%Y-%m-%d")
    close = pd.to_numeric(f["close"], errors="coerce")
    high = pd.to_numeric(f["high"], errors="coerce") if "high" in f.columns else close
    low = pd.to_numeric(f["low"], errors="coerce") if "low" in f.columns else close
    vol = pd.to_numeric(f["volume"], errors="coerce").fillna(0.0) if "volume" in f.columns else pd.Series(0.0, index=f.index)

    valid = close > 0
    if valid.sum() < 65:
        return None
    f = f.loc[valid].reset_index(drop=True)
    close = pd.to_numeric(f["close"], errors="coerce")
    high = pd.to_numeric(f["high"], errors="coerce") if "high" in f.columns else close
    low = pd.to_numeric(f["low"], errors="coerce") if "low" in f.columns else close
    vol = pd.to_numeric(f["volume"], errors="coerce").fillna(0.0) if "volume" in f.columns else pd.Series(0.0, index=f.index)

    lr = np.log(close / close.shift(1))
    dv = close * vol
    sma20 = close.rolling(20, min_periods=15).mean()
    sma50 = close.rolling(50, min_periods=35).mean()
    sma200 = close.rolling(200, min_periods=120).mean()
    roll_max_252 = close.rolling(252, min_periods=60).max()
    vol_mean_20 = vol.rolling(20, min_periods=10).mean()

    out = pd.DataFrame({
        "symbol": symbol,
        "date": f["date"].values,
        "close": close.values,
        "ret_1d": close.pct_change(1).values,
        "ret_5d": close.pct_change(5).values,
        "ret_20d": close.pct_change(20).values,
        "ret_60d": close.pct_change(60).values,
        "ret_126d": close.pct_change(126).values,
        "ret_252d": close.pct_change(252).values,
        "mom_12_1": (close.shift(21) / close.shift(252) - 1.0).values,
        "dist_sma20": (close / sma20 - 1.0).values,
        "dist_sma50": (close / sma50 - 1.0).values,
        "dist_sma200": (close / sma200 - 1.0).values,
        "drawdown_52w": (close / roll_max_252 - 1.0).values,
        "rv_21d": (lr.rolling(21, min_periods=15).std() * np.sqrt(252.0)).values,
        "rv_63d": (lr.rolling(63, min_periods=40).std() * np.sqrt(252.0)).values,
        "downside_dev_21": (lr.clip(upper=0.0).rolling(21, min_periods=15).std() * np.sqrt(252.0)).values,
        "dollar_vol_20d": dv.rolling(20, min_periods=10).mean().values,
        "rvol_20d": (vol / vol_mean_20.replace(0.0, np.nan)).values,
        "amihud_20d": ((lr.abs() / dv.replace(0.0, np.nan)).rolling(20, min_periods=10).mean() * 1e9).values,
        "hl_range_20d": (((high - low) / close).rolling(20, min_periods=10).mean()).values,
        # Strictly causal future targets for walk-forward training only
        "fwd_ret_5d": (close.shift(-5) / close - 1.0).values,
        "fwd_ret_20d": (close.shift(-20) / close - 1.0).values,
        "fwd_ret_60d": (close.shift(-60) / close - 1.0).values,
        "fwd_ret_252d": (close.shift(-252) / close - 1.0).values,
    })
    return out


def materialize_price_features(
    market: str,
    *,
    limit: int | None = None,
    tail_bars: int = 360,
) -> dict[str, Any]:
    """Build or refresh the PIT Parquet feature panel for ``market``."""
    mkt = "IN" if market.upper() in {"IN", "INDIA"} else "US"
    pdir = SETTINGS.price_dir / mkt
    if not pdir.exists():
        return {"market": mkt, "error": "no price directory", "n_rows": 0}

    files = sorted(f for f in pdir.glob("*.parquet") if not f.stem.startswith(("^", "_")))
    if limit:
        files = files[:limit]

    frames: list[pd.DataFrame] = []
    skipped = 0
    for fp in files:
        try:
            df = pd.read_parquet(fp)
            if tail_bars and len(df) > tail_bars:
                df = df.tail(tail_bars).reset_index(drop=True)
            sym = fp.stem.split(".")[0].upper()
            feat = _compute_symbol_features(df, sym)
            if feat is not None and not feat.empty:
                frames.append(feat)
            else:
                skipped += 1
        except Exception:  # noqa: BLE001
            skipped += 1

    if not frames:
        return {"market": mkt, "n_symbols": 0, "n_rows": 0, "skipped": skipped}

    full = pd.concat(frames, ignore_index=True)
    # Use Polars to sort and write compressed Parquet cleanly
    pl_df = pl.from_pandas(full).sort(["date", "symbol"])
    out_path = panel_path(mkt)
    pl_df.write_parquet(out_path, compression="zstd")

    meta_str = f"{mkt}|{len(pl_df)}|{pl_df['symbol'].n_unique()}|{feature_set_version()}"
    ds_ver = hashlib.sha256(meta_str.encode()).hexdigest()[:12]
    return {
        "market": mkt,
        "path": str(out_path),
        "n_rows": int(pl_df.height),
        "n_symbols": int(pl_df["symbol"].n_unique()),
        "date_min": str(pl_df["date"].min()),
        "date_max": str(pl_df["date"].max()),
        "skipped": skipped,
        "feature_set_version": feature_set_version(),
        "dataset_version": ds_ver,
    }


def query_latest_features(market: str) -> pd.DataFrame:
    """Query the latest PIT feature cross-section via DuckDB."""
    fp = panel_path(market)
    if not fp.exists():
        materialize_price_features(market)
    if not fp.exists():
        return pd.DataFrame()
    sql = """
        SELECT * FROM read_parquet(?)
        QUALIFY row_number() OVER (PARTITION BY symbol ORDER BY date DESC) = 1
    """
    con = duckdb.connect(database=":memory:")
    try:
        return con.execute(sql, [str(fp)]).fetchdf()
    finally:
        con.close()


def query_panel(market: str, *, min_date: str | None = None) -> pd.DataFrame:
    """Load the PIT feature panel via DuckDB with optional date filter."""
    fp = panel_path(market)
    if not fp.exists():
        materialize_price_features(market)
    if not fp.exists():
        return pd.DataFrame()
    con = duckdb.connect(database=":memory:")
    try:
        if min_date:
            return con.execute(
                "SELECT * FROM read_parquet(?) WHERE date >= ? ORDER BY date, symbol",
                [str(fp), min_date],
            ).fetchdf()
        return con.execute(
            "SELECT * FROM read_parquet(?) ORDER BY date, symbol",
            [str(fp)],
        ).fetchdf()
    finally:
        con.close()


def pit_coverage_report() -> dict[str, Any]:
    """Summarize PIT feature store, price freshness, and fundamental filed_at coverage."""
    from sqlalchemy import func, select
    from apex.db import SessionLocal
    from apex.models import FundamentalSnapshot, Security, ListingStatus

    report: dict[str, Any] = {"generated_at": datetime.now(timezone.utc).isoformat(), "markets": {}}
    today = date.today()
    for mkt in ("IN", "US"):
        pdir = SETTINGS.price_dir / mkt
        parquets = [f for f in pdir.glob("*.parquet") if not f.stem.startswith(("^", "_"))] if pdir.exists() else []
        fp = panel_path(mkt)
        panel_meta: dict[str, Any] = {"exists": fp.exists()}
        if fp.exists():
            con = duckdb.connect(database=":memory:")
            try:
                row = con.execute(
                    "SELECT count(*), count(DISTINCT symbol), min(date), max(date) FROM read_parquet(?)",
                    [str(fp)],
                ).fetchone()
                panel_meta.update({
                    "n_rows": int(row[0]),
                    "n_symbols": int(row[1]),
                    "date_min": str(row[2]),
                    "date_max": str(row[3]),
                    "age_days": (today - date.fromisoformat(str(row[3])[:10])).days if row[3] else None,
                })
            finally:
                con.close()
        report["markets"][mkt] = {
            "price_parquets": len(parquets),
            "feature_panel": panel_meta,
        }

    with SessionLocal() as s:
        total_sec = s.execute(select(func.count()).select_from(Security).where(Security.status == ListingStatus.ACTIVE)).scalar() or 0
        with_sector = s.execute(select(func.count()).select_from(Security).where(Security.sector.isnot(None), Security.sector != "")).scalar() or 0
        total_fund = s.execute(select(func.count()).select_from(FundamentalSnapshot)).scalar() or 0
        with_filed = s.execute(select(func.count()).select_from(FundamentalSnapshot).where(FundamentalSnapshot.filed_at.isnot(None))).scalar() or 0
    report["db"] = {
        "active_securities": int(total_sec),
        "securities_with_sector": int(with_sector),
        "fundamental_snapshots": int(total_fund),
        "fundamentals_with_filed_at": int(with_filed),
        "feature_set_version": feature_set_version(),
    }
    return report


__all__ = [
    "materialize_price_features",
    "query_latest_features",
    "query_panel",
    "pit_coverage_report",
    "panel_path",
]
