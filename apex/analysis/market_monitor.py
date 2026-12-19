"""Request-driven five-minute market snapshots, separate from daily research bars."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from math import isfinite
from threading import Lock
from time import monotonic
from zoneinfo import ZoneInfo

import pandas as pd

from apex.analysis import prices
from apex.core.markets import MARKETS, MarketAdapter
from apex.logging import get_logger
from market_holidays import is_trading_day

log = get_logger("apex.analysis.market_monitor")

REFRESH_SECONDS = 60
BASKETS = {
    "IN": (("^NSEI", "NIFTY 50"), ("^NSEBANK", "NIFTY Bank"),
           ("RELIANCE.NS", "Reliance Industries"), ("HDFCBANK.NS", "HDFC Bank"),
           ("TCS.NS", "Tata Consultancy Services"), ("INFY.NS", "Infosys")),
    "US": (("SPY", "S&P 500 ETF"), ("QQQ", "Nasdaq-100 ETF"),
           ("IWM", "Russell 2000 ETF"), ("AAPL", "Apple"),
           ("MSFT", "Microsoft"), ("NVDA", "NVIDIA")),
}

_locks = {market: Lock() for market in BASKETS}
_next_fetch: dict[str, float] = {}
_intraday: dict[str, dict] = {market: {} for market in BASKETS}
_last_received: dict[str, set[str]] = {market: set() for market in BASKETS}


def _number(value) -> float | None:
    if pd.isna(value):
        return None
    number = float(value)
    return number if isfinite(number) and number > 0 else None


def _change(close: float, prior: float | None) -> float | None:
    return round((close / prior - 1) * 100, 4) if prior else None


def _download(symbols: list[str]) -> pd.DataFrame | None:
    return prices.download_yf(
        symbols, period="5d", interval="5m", group_by="ticker", auto_adjust=False,
        prepost=False, ignore_tz=False, progress=False, threads=3, timeout=6,
    )


def _intraday_quote(raw: pd.DataFrame, symbol: str, market: MarketAdapter,
                    retrieved_at: datetime) -> dict | None:
    frame = prices._extract_batch_frame(raw, symbol)
    if frame is None or frame["date"].dt.tz is None:
        return None
    local = frame["date"].dt.tz_convert(ZoneInfo(market.timezone))
    frame = frame.assign(date=local, session=local.dt.date)
    # Ignore quotes outside the requested regular session and invalid prices.
    frame = frame.loc[
        frame["close"].map(_number).notna()
        & local.lt(retrieved_at)
        & local.dt.time.ge(market.open_time)
        & local.dt.time.lt(market.close_time)
    ].sort_values("date").drop_duplicates("date", keep="last")
    if frame.empty:
        return None
    session_date = frame["session"].iloc[-1]
    session = frame.loc[frame["session"] == session_date]
    previous = frame.loc[frame["session"] < session_date]
    prior = float(previous["close"].iloc[-1]) if not previous.empty else None
    close = float(session["close"].iloc[-1])
    bar_start = session["date"].iloc[-1]
    bar_end = bar_start + timedelta(minutes=5)
    return {
        "source": "yahoo_finance",
        "interval": "5m",
        "session_date": session_date.isoformat(),
        "bar_start": bar_start.isoformat(),
        "bar_end": bar_end.isoformat(),
        "bar_complete_at_retrieval": bar_end <= retrieved_at,
        "retrieved_at": retrieved_at.isoformat(),
        "last": close,
        "previous_session_close": prior,
        "change_pct": _change(close, prior),
        "session_low": _number(session["low"].min()) if "low" in session else None,
        "session_high": _number(session["high"].max()) if "high" in session else None,
        "series": [{"time": stamp.isoformat(), "close": float(value)}
                   for stamp, value in zip(session["date"], session["close"])],
    }


def _daily_quote(market: str, symbol: str) -> dict:
    try:
        frame = prices.load(market, symbol)
        frame = frame.loc[frame["close"].map(_number).notna()]
    except (OSError, ValueError, KeyError):
        log.warning("market_monitor_daily_read_failed", market=market, symbol=symbol)
        return {"status": "unavailable"}
    if frame.empty:
        return {"status": "unavailable"}
    last = frame.iloc[-1]
    close = float(last["close"])
    prior = float(frame["close"].iloc[-2]) if len(frame) > 1 else None
    return {
        "status": "daily_fallback",
        "source": "local_yahoo_finance_adjusted",
        "interval": "1d",
        "session_date": last["date"].date().isoformat(),
        "last": close,
        "previous_session_close": prior,
        "change_pct": _change(close, prior),
    }


def _refresh(market: MarketAdapter) -> None:
    code = market.code
    if monotonic() < _next_fetch.get(code, 0):
        return
    symbols = [symbol for symbol, _ in BASKETS[code]]
    received = set()
    try:
        raw = _download(symbols)
        retrieved_at = datetime.now(timezone.utc)
        if raw is not None and not raw.empty:
            for symbol in symbols:
                quote = _intraday_quote(raw, symbol, market, retrieved_at)
                if quote is None:
                    continue
                old = _intraday[code].get(symbol)
                if old and datetime.fromisoformat(old["bar_start"]) > datetime.fromisoformat(
                    quote["bar_start"]
                ):
                    continue
                _intraday[code][symbol] = quote
                received.add(symbol)
    except Exception as exc:
        log.warning("market_monitor_fetch_failed", market=code, error=str(exc))
    _last_received[code] = received
    _next_fetch[code] = monotonic() + REFRESH_SECONDS


def snapshot(code: str) -> dict:
    market = MARKETS[code]
    with _locks[code]:
        _refresh(market)
        rows = []
        for symbol, name in BASKETS[code]:
            quote = _intraday[code].get(symbol)
            if symbol in _last_received[code]:
                data = {**quote, "status": "intraday"}
            else:
                data = _daily_quote(code, symbol)
                if quote and quote["session_date"] >= data.get("session_date", ""):
                    data = {**quote, "status": "cached_intraday"}
            rows.append({"symbol": symbol, "name": name, **data})

    now = datetime.now(timezone.utc)
    local = now.astimezone(ZoneInfo(market.timezone))
    calendar_name = "India" if code == "IN" else "US"
    scheduled = is_trading_day(calendar_name, local.date())
    regular_hours = scheduled and market.open_time <= local.time() < market.close_time
    for row in rows:
        stamp = row.get("bar_end")
        if stamp:
            row["bar_age_seconds"] = max(0, int((now - datetime.fromisoformat(stamp)).total_seconds()))
            row["current_session"] = row["session_date"] == local.date()
    benchmark = rows[0]
    session = benchmark.get("session_date")
    comparable = [
        row["change_pct"] for row in rows
        if benchmark.get("interval") == "5m"
        and row.get("interval") == "5m"
        and row.get("session_date") == session
        and row["change_pct"] is not None
    ]
    return {
        "market": code,
        "currency": market.currency,
        "timezone": market.timezone,
        "generated_at": now.isoformat(),
        "regular_session_scheduled_now": regular_hours,
        "is_scheduled_trading_day": scheduled,
        "refresh_seconds": REFRESH_SECONDS,
        "session_date": session,
        "breadth": {
            "up": sum(change > 0 for change in comparable),
            "down": sum(change < 0 for change in comparable),
            "flat": sum(change == 0 for change in comparable),
            "sample_size": len(comparable),
            "basket_size": len(rows),
        },
        "instruments": rows,
    }


def security_quote(code: str, symbol: str) -> dict | None:
    """A timestamped regular-session bar for the company inspector."""
    if any(symbol == ticker for ticker, _ in BASKETS[code]):
        return next(row for row in snapshot(code)["instruments"] if row["symbol"] == symbol)
    try:
        raw = _download([symbol])
        if raw is not None and not raw.empty:
            quote = _intraday_quote(raw, symbol, MARKETS[code], datetime.now(timezone.utc))
            if quote:
                return {**quote, "status": "intraday"}
    except Exception as exc:
        log.warning("company_quote_failed", market=code, symbol=symbol, error=str(exc))
    return None
