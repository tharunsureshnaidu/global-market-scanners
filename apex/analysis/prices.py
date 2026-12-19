"""Price store — per-symbol daily OHLCV parquet under data/prices/<mkt>/.

Layout: ``<price_dir>/<COUNTRY>/<SYMBOL>.parquet`` with columns
``date, open, high, low, close, volume`` (tz-naive dates, split-adjusted via
yfinance auto_adjust). Workers read/write through these helpers only.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from typing import Any

import pandas as pd

from apex.config import SETTINGS
from apex.logging import get_logger

log = get_logger("apex.analysis.prices")

COLS = ["date", "open", "high", "low", "close", "volume"]

_download_lock = Lock()


def download_yf(*args, **kwargs) -> pd.DataFrame | None:
    """Serialize yfinance 1.2 batch calls, which share module-level result state."""
    import yfinance as yf

    with _download_lock:
        return yf.download(*args, **kwargs)


def _safe(symbol: str) -> str:
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in symbol)


def path_for(country: str, symbol: str) -> Path:
    return SETTINGS.price_dir / country.upper() / f"{_safe(symbol)}.parquet"


def load(country: str, symbol: str) -> pd.DataFrame:
    p = path_for(country, symbol)
    if not p.exists():
        return pd.DataFrame(columns=COLS)
    df = pd.read_parquet(p)
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()
    return df.sort_values("date").reset_index(drop=True)


def save(country: str, symbol: str, df: pd.DataFrame) -> Path:
    p = path_for(country, symbol)
    p.parent.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"]).dt.tz_localize(None).dt.normalize()
    for c in COLS:
        if c not in out.columns:
            out[c] = float("nan") if c != "volume" else 0
    out = out[COLS].dropna(subset=["close"])
    with NamedTemporaryFile(dir=p.parent, prefix=f".{p.stem}.", suffix=".tmp",
                            delete=False) as handle:
        tmp = Path(handle.name)
    try:
        out.to_parquet(tmp, index=False)
        tmp.replace(p)
    finally:
        tmp.unlink(missing_ok=True)
    return p


def append(country: str, symbol: str, new_bars: pd.DataFrame) -> int:
    """Merge new bars into the store, dedupe on date, keep last. Returns rows added."""
    old = load(country, symbol)
    new = new_bars.copy()
    new["date"] = pd.to_datetime(new["date"]).dt.tz_localize(None).dt.normalize()
    combined = pd.concat([old, new], ignore_index=True)
    combined = combined.drop_duplicates("date", keep="last").sort_values("date")
    added = len(combined) - len(old)
    if not combined.empty:
        save(country, symbol, combined)
    return max(added, 0)


def p_exists(country: str, symbol: str) -> bool:
    return path_for(country, symbol).exists()


def freshness(country: str, symbol: str) -> dict[str, Any]:
    df = load(country, symbol)
    if df.empty:
        return {"bars": 0, "last_date": None, "stale_days": None}
    last = df["date"].max().date()
    return {
        "bars": len(df),
        "last_date": str(last),
        "stale_days": (date.today() - last).days,
    }


def fetch_yf(symbol: str, period: str = "1y") -> pd.DataFrame:
    """Download daily bars via yfinance -> normalized frame."""
    df = download_yf(
        symbol, period=period, interval="1d", auto_adjust=True, progress=False
    )
    if df is None or df.empty:
        return pd.DataFrame(columns=COLS)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.reset_index().rename(columns={"Date": "date", "index": "date"})
    df["date"] = pd.to_datetime(df["date"])
    for src, dst in [("Open", "open"), ("High", "high"), ("Low", "low"),
                     ("Close", "close"), ("Volume", "volume")]:
        if src in df.columns and dst not in df.columns:
            df = df.rename(columns={src: dst})
    return df[COLS] if all(c in df.columns for c in COLS) else pd.DataFrame(columns=COLS)


def update_symbol(country: str, yf_symbol: str, lookback_days: int = 400) -> int:
    """Incremental refresh: fetch ~lookback days and merge."""
    end = date.today()
    start = end - timedelta(days=lookback_days)
    df = download_yf(
        yf_symbol, start=start.isoformat(), end=(end + timedelta(days=1)).isoformat(),
        interval="1d", auto_adjust=True, progress=False,
    )
    if df is None or df.empty:
        return 0
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.reset_index().rename(columns={"Date": "date", "index": "date"})
    rename = {"Open": "open", "High": "high", "Low": "low",
              "Close": "close", "Volume": "volume"}
    df = df.rename(columns=rename)
    keep = [c for c in COLS if c in df.columns]
    return append(country, yf_symbol, df[keep])


def backfill_symbol(
    country: str,
    yf_symbol: str,
    *,
    period: str = "10y",
    min_bars: int = 1000,
) -> dict[str, Any]:
    """Deepen one symbol's history to ``period`` when below ``min_bars``.

    Full refetch + overwrite (not append): yfinance ``auto_adjust``
    normalizes the whole series to the latest corporate actions, so
    merging vintages of differently-adjusted bars would corrupt prices.
    A complete refetch is self-consistent.
    """
    old = load(country, yf_symbol)
    if len(old) >= min_bars:
        return {"symbol": yf_symbol, "skipped": "already deep",
                "bars": len(old)}
    df = fetch_yf(yf_symbol, period=period)
    if df.empty:
        return {"symbol": yf_symbol, "error": "fetch returned empty"}
    save(country, yf_symbol, df)
    return {"symbol": yf_symbol, "bars": len(df),
            "first": str(df["date"].min().date()),
            "last": str(df["date"].max().date()),
            "previous_bars": len(old)}


def stored_symbols(country: str) -> list[str]:
    """Symbols with a parquet in the store for ``country``."""
    d = SETTINGS.price_dir / country.upper()
    if not d.exists():
        return []
    return sorted(p.stem for p in d.glob("*.parquet") if not p.name.endswith(".tmp.parquet"))


def _extract_batch_frame(raw: pd.DataFrame, sym: str) -> pd.DataFrame | None:
    """Extract and normalize one symbol's OHLCV frame from a batch yf.download."""
    if isinstance(raw.columns, pd.MultiIndex):
        if sym in raw.columns.get_level_values(0):
            sub = raw[sym]
        elif sym in raw.columns.get_level_values(1):
            sub = raw.xs(sym, axis=1, level=1)
        else:
            return None
    else:
        sub = raw
    df = sub.reset_index()
    df.columns = [str(c).lower() for c in df.columns]
    for cand in ("datetime", "index", "date"):
        if "date" not in df.columns and cand in df.columns:
            df = df.rename(columns={cand: "date"})
            break
    keep = [c for c in COLS if c in df.columns]
    if "close" not in keep or "date" not in keep:
        return None
    out = df[keep].dropna(subset=["close"]).copy()
    if out.empty:
        return None
    out["date"] = pd.to_datetime(out["date"])
    return out


def update_batch(
    country: str,
    yf_symbols: list[str],
    *,
    period_new: str = "2y",
    lookback_days: int = 14,
    min_deep_bars: int = 300,
    batch_size: int = 50,
    sleep: float = 0.5,
) -> dict[str, Any]:
    """Fast bulk price refresh: 2y backfill for shallow symbols, 14d append for deep ones."""
    import time

    deduped = list(dict.fromkeys(s for s in yf_symbols if s))
    shallow: list[str] = []
    deep: list[str] = []
    for s in deduped:
        if len(load(country, s)) < min_deep_bars:
            shallow.append(s)
        else:
            deep.append(s)

    ok = fail = 0
    if shallow:
        res = backfill_batch(
            country, shallow, period=period_new,
            batch_size=batch_size, min_bars=min_deep_bars, sleep=sleep,
        )
        ok += int(res.get("fetched", 0))
        fail += int(res.get("n_errors", 0))

    if deep:
        end = date.today()
        start = end - timedelta(days=lookback_days)
        for i in range(0, len(deep), batch_size):
            chunk = deep[i:i + batch_size]
            try:
                raw = download_yf(
                    chunk,
                    start=start.isoformat(),
                    end=(end + timedelta(days=1)).isoformat(),
                    interval="1d",
                    auto_adjust=True,
                    progress=False,
                    group_by="ticker",
                )
            except Exception:  # noqa: BLE001
                fail += len(chunk)
                if sleep:
                    time.sleep(sleep)
                continue
            if raw is None or raw.empty:
                fail += len(chunk)
                if sleep:
                    time.sleep(sleep)
                continue
            for sym in chunk:
                try:
                    df = _extract_batch_frame(raw, sym)
                    if df is None or df.empty:
                        fail += 1
                        continue
                    append(country, sym, df)
                    ok += 1
                except Exception:  # noqa: BLE001
                    fail += 1
            if sleep:
                time.sleep(sleep)

    return {"requested": len(deduped), "ok": ok, "fail": fail,
            "shallow": len(shallow), "deep": len(deep)}


def ensure_fresh(
    country: str,
    yf_symbol: str,
    *,
    period: str = "2y",
    min_bars: int = 250,
    max_stale_days: int = 1,
) -> pd.DataFrame:
    """Load stored bars, fetching/updating on demand if missing or stale."""
    df = load(country, yf_symbol)
    try:
        if len(df) < min_bars:
            fetched = fetch_yf(yf_symbol, period=period)
            if not fetched.empty:
                save(country, yf_symbol, fetched)
                return load(country, yf_symbol)
            return df
        last = df["date"].max().date()
        if (date.today() - last).days >= max_stale_days:
            update_symbol(country, yf_symbol, lookback_days=14)
            return load(country, yf_symbol)
    except Exception as exc:  # noqa: BLE001
        log.debug("ensure_fresh_failed", symbol=yf_symbol, error=str(exc)[:120])
    return df


def live_quote(yf_symbol: str) -> dict[str, Any] | None:
    """Fast real-time/latest quote snapshot via yfinance fast_info."""
    try:
        import yfinance as yf

        fi = yf.Ticker(yf_symbol).fast_info
        last = getattr(fi, "last_price", None)
        if last is None:
            return None
        prev = getattr(fi, "previous_close", None)
        chg_pct = ((float(last) / float(prev) - 1.0) * 100.0) if prev else None
        return {
            "symbol": yf_symbol,
            "last_price": round(float(last), 4),
            "previous_close": round(float(prev), 4) if prev is not None else None,
            "change_pct": round(chg_pct, 2) if chg_pct is not None else None,
            "day_high": getattr(fi, "day_high", None),
            "day_low": getattr(fi, "day_low", None),
            "last_volume": getattr(fi, "last_volume", None),
            "currency": getattr(fi, "currency", None),
            "retrieved_at": datetime.now(timezone.utc).isoformat(),
        }
    except Exception:  # noqa: BLE001
        return None


def backfill_batch(
    country: str,
    yf_symbols: list[str],
    *,
    period: str = "5y",
    batch_size: int = 50,
    min_bars: int = 1000,
    sleep: float = 1.0,
) -> dict[str, Any]:
    """Bulk deep-history fetch via ``yf.download`` on ticker batches.

    One HTTP session per batch — ~50x cheaper than per-symbol calls.
    Each ticker's frame is normalized and ``save()``d independently so a
    bad ticker never corrupts the batch. Symbols already >= ``min_bars``
    are skipped without fetching.
    """
    import time

    todo = [s for s in yf_symbols
            if len(load(country, s)) < min_bars]
    skipped = len(yf_symbols) - len(todo)
    done, errors = 0, []
    for i in range(0, len(todo), batch_size):
        chunk = todo[i:i + batch_size]
        try:
            raw = download_yf(chunk, period=period, interval="1d",
                              auto_adjust=True, progress=False,
                              group_by="ticker")
        except Exception as exc:  # noqa: BLE001
            errors.extend({"symbol": s, "error": str(exc)[:150]}
                          for s in chunk)
            if sleep:
                time.sleep(sleep)
            continue
        if raw is None or raw.empty:
            errors.extend({"symbol": s, "error": "empty batch"}
                          for s in chunk)
            if sleep:
                time.sleep(sleep)
            continue
        # multi-ticker frame: columns are (field, ticker) with
        # group_by='ticker' → actually (ticker, field); normalize either
        for sym in chunk:
            try:
                df = _extract_batch_frame(raw, sym)
                if df is None or df.empty:
                    errors.append({"symbol": sym,
                                   "error": "not in response"})
                    continue
                save(country, sym, df)
                done += 1
            except Exception as exc:  # noqa: BLE001
                errors.append({"symbol": sym,
                               "error": str(exc)[:150]})
        if sleep:
            time.sleep(sleep)
    return {"requested": len(yf_symbols), "fetched": done,
            "skipped_deep": skipped, "errors": errors[:20],
            "n_errors": len(errors)}


def universe_yf_symbols(country: str, *, limit: int | None = None,
                        min_bars: int = 0) -> list[str]:
    """yfinance symbols for ACTIVE securities in ``country``.

    Reads ``provider_refs['yfinance']`` (falls back to raw symbol).
    ``min_bars`` pre-filters out symbols whose store file is already
    deep enough — avoids pointless refetches.
    """
    from sqlalchemy import select

    from apex.db import SessionLocal, init_db
    from apex.models import ListingStatus, Security

    init_db()
    out: list[str] = []
    with SessionLocal() as s:
        rows = s.execute(select(Security).where(
            Security.country == country.upper(),
            Security.status == ListingStatus.ACTIVE,
        ).order_by(Security.symbol)).scalars().all()
        for r in rows:
            yfs = r.yf_symbol
            if not yfs:
                continue
            if min_bars:
                if len(load(country, yfs)) >= min_bars:
                    continue
            out.append(yfs)
            if limit and len(out) >= limit:
                break
    return out
