"""Company IR / newsroom source registry and crawler.

Companies publish material news (order wins, expansions, management
changes) on their own IR pages before/alongside exchange filings. This
module keeps a registry of per-symbol IR sources and polls them into
``news_items`` at ``COMPANY_STATEMENT`` tier — the same evidence plane
as RSS and filings, so downstream classification/event extraction is
unchanged.

Honesty contract:
- Sources are explicitly registered (symbol + URL + kind); nothing is
  auto-discovered or guessed.
- ``html`` sources yield link candidates only — we store the article
  URL + anchor text, we do NOT fetch every article body (bounded
  politeness; DocumentWorker can fetch on demand).
- Dedupe is the shared content-hash path in ``ingest_items``.
"""
from __future__ import annotations

import re
from datetime import datetime
from typing import Any
from urllib.parse import urljoin, urlparse

import requests
from sqlalchemy import select

from apex.db import SessionLocal, init_db
from apex.logging import get_logger
from apex.models import IrSource, SourceTier

log = get_logger("apex.intelligence.ir")

UA = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    )
}
TIMEOUT = 30
MAX_LINKS_PER_SOURCE = 30

_LINK_RE = re.compile(r'<a\s[^>]*href=["\']([^"\']+)["\'][^>]*>(.*?)</a>',
                      re.IGNORECASE | re.DOTALL)
_TAG_RE = re.compile(r"<[^>]+>")
_SKIP_EXT = (".css", ".js", ".png", ".jpg", ".jpeg", ".gif", ".svg",
             ".ico", ".pdf", ".zip", ".woff", ".xml")
_PRESS_HINTS = ("press", "news", "media", "investor", "announcement",
                "release", "ir/", "newsroom", "updates", "media-release")


def _utcnow() -> datetime:
    return datetime.utcnow()


def register_source(symbol: str, url: str, *, market: str = "IN",
                    name: str = "", kind: str = "html"
                    ) -> dict[str, Any]:
    """Register (or re-enable) an IR/newsroom source for a symbol."""
    init_db()
    kind = "rss" if kind == "rss" else "html"
    with SessionLocal() as s:
        row = s.execute(select(IrSource).where(
            IrSource.market == market.upper(),
            IrSource.symbol == symbol.upper(),
            IrSource.url == url)).scalar_one_or_none()
        if row is None:
            row = IrSource(market=market.upper(), symbol=symbol.upper(),
                           url=url, kind=kind, name=name or symbol.upper())
            s.add(row)
        else:
            row.enabled = True
            row.kind = kind
            if name:
                row.name = name
        s.commit()
        return {"source_id": row.source_id, "symbol": row.symbol,
                "url": row.url, "kind": row.kind, "enabled": row.enabled}


def list_sources(*, market: str | None = None,
                 enabled_only: bool = False) -> list[dict[str, Any]]:
    init_db()
    with SessionLocal() as s:
        q = select(IrSource).order_by(IrSource.symbol)
        if market:
            q = q.where(IrSource.market == market.upper())
        if enabled_only:
            q = q.where(IrSource.enabled.is_(True))
        rows = s.execute(q).scalars().all()
    return [{"source_id": r.source_id, "symbol": r.symbol,
             "market": r.market, "name": r.name, "url": r.url,
             "kind": r.kind, "enabled": r.enabled,
             "last_polled_at": str(r.last_polled_at),
             "last_status": r.last_status, "last_error": r.last_error,
             "n_items_seen": r.n_items_seen} for r in rows]


def set_enabled(source_id: str, enabled: bool) -> bool:
    init_db()
    with SessionLocal() as s:
        row = s.get(IrSource, source_id)
        if row is None:
            return False
        row.enabled = enabled
        s.commit()
        return True


def _same_site(base: str, link: str) -> bool:
    b, l = urlparse(base), urlparse(link)
    return bool(l.netloc) and l.netloc == b.netloc


def extract_article_links(html: str, page_url: str,
                          limit: int = MAX_LINKS_PER_SOURCE
                          ) -> list[dict[str, str]]:
    """Mine an IR/newsroom HTML page for article links.

    Keeps same-site links whose URL or anchor text looks
    press-release-ish; skips assets, anchors, mailto and pagination.
    Order is document order (IR pages are newest-first by convention).
    """
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for href, inner in _LINK_RE.findall(html or ""):
        href = href.strip()
        if not href or href.startswith(("#", "javascript:", "mailto:")):
            continue
        url = urljoin(page_url, href.split("#")[0])
        if urlparse(url).path.lower().endswith(_SKIP_EXT):
            continue
        if not _same_site(page_url, url):
            continue
        text = _TAG_RE.sub(" ", inner)
        text = re.sub(r"\s+", " ", text).strip()
        probe = f"{url} {text}".lower()
        if not any(h in probe for h in _PRESS_HINTS):
            continue
        if len(text) < 8:  # nav crumbs, not articles
            continue
        if url in seen:
            continue
        seen.add(url)
        out.append({"title": text[:300], "link": url,
                    "description": "", "published": None})
        if len(out) >= limit:
            break
    return out


def _fetch(url: str) -> str:
    r = requests.get(url, headers=UA, timeout=TIMEOUT)
    r.raise_for_status()
    return r.text


def crawl_source(src: IrSource) -> dict[str, Any]:
    """Poll one source → NewsItems. Updates last_* bookkeeping."""
    from apex.workers.news import ingest_items, parse_feed

    feed_name = f"ir:{src.symbol}"
    try:
        body = _fetch(src.url)
        if src.kind == "rss":
            items = parse_feed(body)
        else:
            items = extract_article_links(body, src.url)
        # Company statements outrank media; only override when the
        # classifier didn't already mark it an official disclosure.
        new, dup = ingest_items(
            items, feed=feed_name, market=src.market,
            publisher=src.name or src.symbol,
            tier=SourceTier.COMPANY_STATEMENT)
        status = "ok"
        err = ""
    except Exception as exc:  # noqa: BLE001
        new = dup = 0
        status = "error"
        err = str(exc)[:280]
        log.warning("ir_source_failed", symbol=src.symbol,
                    url=src.url, error=err)
    with SessionLocal() as s:
        row = s.get(IrSource, src.source_id)
        if row is not None:
            row.last_polled_at = _utcnow()
            row.last_status = status
            row.last_error = err
            row.n_items_seen += new
            s.commit()
    return {"source_id": src.source_id, "symbol": src.symbol,
            "status": status, "new": new, "dup": dup, "error": err}


def crawl_sources(*, market: str | None = None) -> dict[str, Any]:
    """Poll every enabled IR source (bounded, sequential)."""
    init_db()
    with SessionLocal() as s:
        q = select(IrSource).where(IrSource.enabled.is_(True))
        if market:
            q = q.where(IrSource.market == market.upper())
        sources = s.execute(q).scalars().all()
    results = [crawl_source(src) for src in sources]
    return {"n_sources": len(sources),
            "new": sum(r["new"] for r in results),
            "dup": sum(r["dup"] for r in results),
            "errors": sum(1 for r in results if r["status"] == "error"),
            "results": results}


DEFAULT_IR_SOURCES: list[tuple[str, str, str, str, str]] = [
    ("AAPL", "US", "Apple Newsroom", "https://www.apple.com/newsroom/rss-feed.rss", "rss"),
    ("MSFT", "US", "Microsoft News", "https://news.microsoft.com/source/feed/", "rss"),
    ("NVDA", "US", "NVIDIA Newsroom", "https://nvidianews.nvidia.com/releases.xml", "rss"),
    ("AMZN", "US", "Amazon Company News", "https://www.aboutamazon.com/news/company-news.rss", "rss"),
    ("GOOGL", "US", "Google Official Blog", "https://blog.google/rss/", "rss"),
    ("HDFCBANK", "IN", "HDFC Bank Press Releases", "https://www.hdfcbank.com/personal/about-us/news-room/press-release", "html"),
    ("ICICIBANK", "IN", "ICICI Bank News Room", "https://www.icicibank.com/about-us/news-room", "html"),
]


def seed_default_ir_sources() -> int:
    """Populate default verified company newsrooms once when empty."""
    init_db()
    with SessionLocal() as s:
        if s.execute(select(IrSource).limit(1)).first() is not None:
            return 0
    added = 0
    for sym, mkt, name, url, kind in DEFAULT_IR_SOURCES:
        register_source(sym, url, market=mkt, name=name, kind=kind)
        added += 1
    return added


__all__ = ["register_source", "list_sources", "set_enabled",
           "extract_article_links", "crawl_source", "crawl_sources",
           "DEFAULT_IR_SOURCES", "seed_default_ir_sources"]
