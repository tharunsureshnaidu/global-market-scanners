"""News & filing workers — RSS, NSE announcements, SEC EDGAR.

Collection rules implemented here:
- dedupe by content hash (never store the same article twice)
- record published_at AND retrieved_at separately
- polite: per-feed min interval, timeout, no retries storm (worker retry
  handles failures)
- cheap deterministic classification on ingest; LLM refinement is a separate
  worker so this one stays fast and always-on
"""

from __future__ import annotations

import hashlib
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any

import requests

from apex.connectors import india as india_conn
from apex.connectors import us as us_conn
from apex.db import SessionLocal
from apex.intelligence.classifier import classify
from apex.logging import get_logger
from apex.models import NewsItem, SourceTier
from apex.workers.base import Schedule, Worker

log = get_logger("apex.workers.news")

UA = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    )
}
TIMEOUT = 20

# ---------------------------------------------------------------------------
# Feed registry — free public RSS/Atom sources. Edit freely.
# ---------------------------------------------------------------------------

FEEDS: list[dict[str, str]] = [
    # India — business press
    {"name": "economic-times-markets", "url": "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms", "market": "IN"},
    {"name": "et-companies", "url": "https://economictimes.indiatimes.com/markets/stocks/rssfeeds/2146842.cms", "market": "IN"},
    {"name": "livemint-markets", "url": "https://www.livemint.com/rss/markets", "market": "IN"},
    {"name": "livemint-companies", "url": "https://www.livemint.com/rss/companies", "market": "IN"},
    {"name": "moneycontrol-markets", "url": "https://www.moneycontrol.com/rss/latestnews.xml", "market": "IN"},
    {"name": "businesstoday-markets", "url": "https://www.businesstoday.in/rss/markets-65", "market": "IN"},
    # India — exchanges / regulators
    {"name": "nse-announcements", "url": "https://nsearchives.nseindia.com/content/RSS/Online_announcements.xml", "market": "IN"},
    {"name": "sebi-news", "url": "https://www.sebi.gov.in/sebirss.xml", "market": "IN"},
    # US — wires/press
    {"name": "marketwatch-top", "url": "https://feeds.content.dowjones.io/public/rss/mw_topstories", "market": "US"},
    {"name": "sec-press", "url": "https://www.sec.gov/news/pressreleases.rss", "market": "US"},
    {"name": "fed-press", "url": "https://www.federalreserve.gov/feeds/press_all.xml", "market": "US"},
    {"name": "cnbc-markets", "url": "https://www.cnbc.com/id/100003114/device/rss/rss.html", "market": "US"},
    {"name": "rbi-press", "url": "https://rbi.org.in/pressreleases_rss.xml", "market": "IN"},
    {"name": "cnbc-investing", "url": "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=15839069", "market": "US"},
    {"name": "google-us-mkts", "url": "https://news.google.com/rss/search?q=US+stocks+OR+earnings+when:1d&hl=en-US&gl=US&ceid=US:en", "market": "US"},
    {"name": "ft-markets", "url": "https://www.ft.com/rss/home", "market": "GLOBAL"},
    # Macro / cross-market
    {"name": "ecb-press", "url": "https://www.ecb.europa.eu/rss/press.html", "market": "GLOBAL"},
]


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "ignore")).hexdigest()


def _parse_date(value: str | None) -> datetime | None:
    if not value:
        return None
    value = value.strip()
    try:
        return parsedate_to_datetime(value).replace(tzinfo=None)
    except Exception:  # noqa: BLE001
        pass
    for fmt in ("%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%d %H:%M:%S",
                "%Y-%m-%d"):
        try:
            return datetime.strptime(value[:25], fmt).replace(tzinfo=None)
        except ValueError:
            continue
    return None


def _strip_html(html: str) -> str:
    text = re.sub(r"<[^>]+>", " ", html or "")
    return re.sub(r"\s+", " ", text).strip()


def parse_feed(xml_text: str) -> list[dict[str, Any]]:
    """Minimal RSS2/Atom parser -> list of item dicts."""
    items: list[dict[str, Any]] = []
    cleaned = (xml_text or "").lstrip("\ufeff\u00ef\u00bb\u00bf\r\n\t ")
    if not cleaned:
        return items
    try:
        root = ET.fromstring(cleaned.encode("utf-8", "ignore"))
    except ET.ParseError:
        return items
    ns = {"a": "http://www.w3.org/2005/Atom", "c": "http://purl.org/rss/1.0/modules/content/"}
    # RSS <item>
    for it in root.iter("item"):
        def txt(tag: str, parent=it) -> str:
            el = parent.find(tag)
            return (el.text or "").strip() if el is not None else ""
        link = txt("link")
        if not link:
            guid = it.find("guid")
            link = (guid.text or "") if guid is not None else ""
        content = txt("description")
        cdata = it.find("c:encoded", ns)
        if cdata is not None and cdata.text:
            content = cdata.text
        items.append({
            "title": txt("title"),
            "link": link,
            "description": _strip_html(content)[:8000],
            "published": _parse_date(txt("pubDate") or txt("date")),
        })
    # Atom <entry>
    for en in root.iter("{http://www.w3.org/2005/Atom}entry"):
        def atxt(tag: str) -> str:
            el = en.find(f"{{http://www.w3.org/2005/Atom}}{tag}")
            if el is None:
                return ""
            ln = el.find("{http://www.w3.org/2005/Atom}link",
                         ) if tag == "link" else None
            if ln is not None:
                return ln.get("href", "")
            return (el.text or "").strip()
        link_el = en.find("{http://www.w3.org/2005/Atom}link")
        link = link_el.get("href", "") if link_el is not None else ""
        content_el = en.find("{http://www.w3.org/2005/Atom}content")
        summary_el = en.find("{http://www.w3.org/2005/Atom}summary")
        content = (content_el.text if content_el is not None else "") or \
            (summary_el.text if summary_el is not None else "")
        items.append({
            "title": atxt("title"),
            "link": link,
            "description": _strip_html(content or "")[:8000],
            "published": _parse_date(atxt("published") or atxt("updated")),
        })
    return items


def ingest_items(items: list[dict[str, Any]], *, feed: str, market: str,
                 publisher: str = "",
                 tier: SourceTier | None = None) -> tuple[int, int]:
    """Persist new news items; returns (inserted, duplicates)."""
    inserted = dupes = 0
    seen_hashes: set[str] = set()
    with SessionLocal() as s:
        for it in items:
            title = (it.get("title") or "").strip()
            link = (it.get("link") or "").strip()
            desc = (it.get("description") or "").strip()
            if not title:
                continue
            chash = _hash(f"{title}|{link}|{desc[:500]}")
            if chash in seen_hashes:
                dupes += 1
                continue
            exists = s.query(NewsItem).filter(
                NewsItem.content_hash == chash
            ).first()
            if exists:
                seen_hashes.add(chash)
                dupes += 1
                continue
            seen_hashes.add(chash)
            cls = classify(title, desc)
            if tier is not None:
                item_tier = tier
            else:
                item_tier = (SourceTier.OFFICIAL_DISCLOSURE
                             if market == "IN" and "nse" in feed
                             else SourceTier.OFFICIAL_DISCLOSURE
                             if "sec" in feed or "edgar" in feed
                             else SourceTier.ESTABLISHED_MEDIA
                             if any(k in feed for k in (
                                 "reuters", "bloomberg", "livemint",
                                 "economic-times", "business-standard"))
                             else SourceTier.OTHER_MEDIA)
            # Official disclosures are definitionally market-relevant even
            # when the stub text (e.g. "ACR-PD files 8-K") trips no keyword.
            if item_tier in (SourceTier.OFFICIAL_DISCLOSURE,
                             SourceTier.COMPANY_STATEMENT):
                cls["is_financial_news"] = True
                if cls.get("event_type") in {None, "other", "not_financial"}:
                    cls["event_type"] = "other"
                cls["materiality"] = max(float(cls.get("materiality") or 0), 0.45)
                cls["country"] = "US" if market == "US" else (
                    "IN" if market == "IN" else cls.get("country"))
            item = NewsItem(
                url=link[:1000], title=title[:600], publisher=publisher or feed,
                feed=feed, published_at=it.get("published"),
                retrieved_at=_utcnow(), content=desc[:20000],
                content_hash=chash, source_tier=item_tier,
                classification={**cls, "market": market},
                processed=False,
            )
            s.add(item)
            inserted += 1
        s.commit()
    return inserted, dupes


class RSSWorker(Worker):
    name = "rss_collection"
    description = "Poll configured RSS/Atom feeds (IN/US/global)"
    schedule = Schedule(kind="interval", seconds=900)  # 15 min

    def run(self) -> None:
        total_new = total_dup = 0
        for feed in FEEDS:
            if self.stop_requested:
                break
            try:
                r = requests.get(feed["url"], headers=UA, timeout=TIMEOUT)
                r.raise_for_status()
                if r.encoding and r.encoding.lower() == "iso-8859-1" and r.content.startswith(b"\xef\xbb\xbf"):
                    r.encoding = "utf-8"
                items = parse_feed(r.text)
                new, dup = ingest_items(
                    items, feed=feed["name"], market=feed["market"],
                    publisher=feed["name"],
                )
                total_new += new
                total_dup += dup
                self.logger.info("feed_polled", feed=feed["name"],
                                 items=len(items), new=new, dup=dup)
            except Exception as exc:  # noqa: BLE001
                self.logger.warning("feed_failed", feed=feed["name"],
                                    error=str(exc)[:200])
        self.checkpoint("last_poll", {"new": total_new, "dup": total_dup})
        self.logger.info("rss_run_complete", new=total_new, dup=total_dup)


class IndiaFilingsWorker(Worker):
    name = "filings_in"
    description = "NSE corporate announcements -> news_items (official tier)"
    schedule = Schedule(kind="interval", seconds=900)

    def run(self) -> None:
        res = india_conn.nse_announcements(days=1)
        if not res.ok:
            self.logger.warning("nse_announcements_failed", error=res.error)
            return
        items = []
        for r in res.data or []:
            att = str(r.get("attachment") or "").strip()
            link = (
                att
                if att.startswith(("http://", "https://"))
                else (f"https://nsearchives.nseindia.com/corporate/{att}" if att else "")
            )
            items.append({
                "title": f"{r.get('company') or r.get('symbol')}: "
                         f"{r.get('headline', '')}".strip(" :"),
                "link": link,
                "description": str(r.get("headline", "")),
                "published": _parse_date(str(r.get("datetime", ""))),
            })
        new, dup = ingest_items(items, feed="nse-announcements",
                                market="IN", publisher="NSE")
        self.checkpoint("last", {"new": new, "dup": dup})
        self.logger.info("india_filings_run", new=new, dup=dup)


class USFilingsWorker(Worker):
    name = "filings_us"
    description = "SEC EDGAR filing index -> news_items (official tier)"
    schedule = Schedule(kind="interval", seconds=3600)

    # Material forms we surface as events.
    MATERIAL_FORMS = {"8-K", "10-Q", "10-K", "4"}

    def run(self) -> None:
        from apex.db import SessionLocal as SL
        from apex.models import Security

        # Only poll securities that have a CIK and were recently active —
        # full-universe EDGAR polling is rate-limited; start with a rotating
        # slice via checkpoint cursor.
        with SL() as s:
            secs = s.execute(
                __import__("sqlalchemy").select(Security)
                .where(Security.country == "US")
                .where(Security.provider_refs["cik"].as_string() != "")
            ).scalars().all()
        if not secs:
            self.logger.warning("no_us_securities_with_cik")
            return
        cursor = int((self.get_checkpoint("cursor") or {}).get("i", 0))
        batch = secs[cursor:cursor + 150]
        new = dup = 0
        for sec in batch:
            if self.stop_requested:
                break
            cik = (sec.provider_refs or {}).get("cik")
            if not cik:
                continue
            res = us_conn.edgar_submissions(cik)
            if not res.ok:
                continue
            items = []
            for f in (res.data or [])[:10]:
                if f.get("form") not in self.MATERIAL_FORMS:
                    continue
                acc = (f.get("accession") or "").replace("-", "")
                cik_n = str(cik).zfill(10)
                items.append({
                    "title": f"{sec.symbol} files {f['form']} "
                             f"({f.get('filing_date')})",
                    "link": f"https://www.sec.gov/Archives/edgar/data/"
                            f"{int(cik)}/{acc}/{f.get('primary_doc', 'filing')}",
                    "description": f"Form {f['form']} filed {f.get('filing_date')} "
                                   f"for period {f.get('report_date')}",
                    "published": _parse_date(str(f.get("filing_date", ""))),
                })
            n, d = ingest_items(items, feed="sec-edgar",
                                market="US", publisher="SEC EDGAR")
            new += n
            dup += d
        nxt = (cursor + len(batch)) % max(len(secs), 1)
        self.checkpoint("cursor", {"i": nxt})
        self.checkpoint("last", {"new": new, "dup": dup})
        self.logger.info("us_filings_run", new=new, dup=dup, cursor=nxt)


# ---------------------------------------------------------------------------
# GDELT DOC 2.0 — global news event stream (free, no key, ~15min latency)
# ---------------------------------------------------------------------------

# Market-level GDELT queries — OR syntax, sourcecountry bias where useful.
GDELT_QUERIES = [
    {"name": "gdelt-in-markets", "query": '"Nifty" OR "Sensex" OR "NSE"',
     "market": "IN", "sourcecountry": "IN"},
    {"name": "gdelt-us-markets", "query": '"S&P 500" OR "Nasdaq" OR "stock market"',
     "market": "US", "sourcecountry": "US"},
    {"name": "gdelt-global-macro", "query": '"Federal Reserve" OR "RBI" OR "inflation"',
     "market": "GLOBAL", "sourcecountry": ""},
]


def ingest_gdelt(query: str, *, market: str, feed: str = "gdelt",
                 maxrecords: int = 50, timespan: str = "1d",
                 sourcecountry: str = "") -> tuple[int, int]:
    """Pull GDELT articles → NewsItem rows. Returns (inserted, dupes)."""
    from apex.connectors import altdata

    res = altdata.gdelt_articles(
        query, market=market, maxrecords=maxrecords,
        timespan=timespan, sourcecountry=sourcecountry)
    if not res.ok:
        return 0, 0
    items = [{
        "title": a.get("title", ""),
        "link": a.get("url", ""),
        "description": f"{a.get('domain', '')} — "
                       f"{a.get('title', '')}",
        # GDELT seendate is 'YYYYMMDDTHHMMSSZ' UTC
        "published": _parse_date(_gdelt_ts(a.get("seendate", ""))),
    } for a in (res.data or [])]
    return ingest_items(items, feed=feed, market=market,
                        publisher="GDELT")


def _gdelt_ts(s: str) -> str:
    """'20261204T153000Z' → '04/12/2026 15:30:00 UTC' for _parse_date."""
    s = (s or "").strip()
    # GDELT format: YYYYMMDDTHHMMSSZ (15 chars)
    if len(s) >= 15 and s[8] == "T":
        return (f"{s[6:8]}/{s[4:6]}/{s[0:4]} "
                f"{s[9:11]}:{s[11:13]}:{s[13:15]} UTC")
    return s


class GDELTWorker(Worker):
    name = "gdelt_news"
    description = "GDELT DOC 2.0 global news event stream (IN/US/macro)"
    schedule = Schedule(kind="interval", seconds=1800)  # 30 min

    def run(self) -> None:
        total_new = total_dup = 0
        import time
        for i, q in enumerate(GDELT_QUERIES):
            if self.stop_requested:
                break
            if i:
                time.sleep(6)  # GDELT allows ~1 req/5s
            try:
                new, dup = ingest_gdelt(
                    q["query"], market=q["market"], feed=q["name"],
                    sourcecountry=q.get("sourcecountry", ""))
                total_new += new
                total_dup += dup
                self.logger.info("gdelt_polled", query=q["name"],
                                 new=new, dup=dup)
            except Exception as exc:  # noqa: BLE001
                self.logger.warning("gdelt_failed", query=q["name"],
                                    error=str(exc)[:200])
        self.checkpoint("last", {"new": total_new, "dup": total_dup})
        self.logger.info("gdelt_run_complete", new=total_new, dup=total_dup)


def fetch_symbol_news(symbol: str, *, market: str = "US",
                      days: int = 7) -> list[dict]:
    """Per-symbol catalyst feed via Google News RSS (free, no key).

    Returns parsed items [{title, link, published}] — usable by the
    recommender's catalyst section and the local-LLM explainer.
    """
    exchange_hint = ".NS" if market.upper() == "IN" else ""
    from urllib.parse import quote
    query = f"{symbol}{exchange_hint} stock"
    url = ("https://news.google.com/rss/search?q="
           + quote(query)
           + "&hl=en-US&gl=" + ("IN" if market.upper() == "IN" else "US")
           + "&ceid=" + ("IN:en" if market.upper() == "IN" else "US:en"))
    try:
        r = requests.get(url, headers=UA, timeout=TIMEOUT)
        r.raise_for_status()
        return parse_feed(r.text)
    except Exception as exc:  # noqa: BLE001
        log.warning("google_news_failed", symbol=symbol, error=str(exc)[:120])
        return []
