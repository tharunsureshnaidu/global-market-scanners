"""Detailed shareholding-pattern connector — FII/DII/Govt/Public split.

NSE's own JSON APIs (``top-corp-info``) only expose promoter / public /
employee-trust percentages. The full statutory quarterly pattern —
FIIs, DIIs, Government, Public — is published by companies under
SEBI LODR Reg 31 and aggregated by screener.in, whose consolidated
company page carries the quarterly table used here.

Honesty notes:
- This is a THIRD-PARTY aggregation of statutory filings, not an
  exchange endpoint. ``source`` labels say so; ``raw`` keeps every
  scraped cell for audit.
- Screener's "DIIs" row aggregates domestic institutions (incl. mutual
  funds) — there is NO separate MF folio line at this granularity.
- Values are quarter-end REPORTED percentages, never live holdings.
"""
from __future__ import annotations

import re
from datetime import datetime, timezone
from html import unescape
from typing import Any

import requests

from apex.connectors.base import ProviderResult

UA = {"User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                     "AppleWebKit/537.36 (KHTML, like Gecko) "
                     "Chrome/141.0.0.0 Safari/537.36")}
TIMEOUT = 30
BASE = "https://www.screener.in/company/{slug}/consolidated/"

_TR_RE = re.compile(r"<tr[^>]*>(.*?)</tr>", re.S)
_TD_RE = re.compile(r"<td[^>]*>(.*?)</td>", re.S)
_TH_RE = re.compile(r"<th[^>]*>(.*?)</th>", re.S)
_TAG_RE = re.compile(r"<[^>]+>")
_DATE_KEY_RE = re.compile(r'data-date-key="(\d{4}-\d{2}-\d{2})"')
_PCT_RE = re.compile(r"(-?[\d,]+(?:\.\d+)?)%")

# screener row label -> canonical field
_ROW_MAP = {
    "promoters": "promoter",
    "fiis": "fii",
    "diis": "dii",
    "government": "government",
    "public": "public",
}


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def _text(fragment: str) -> str:
    return unescape(_TAG_RE.sub("", fragment)).replace("\xa0", " ").strip()


def _slug(symbol: str) -> str:
    """NSE symbol -> screener URL slug (lowercase, common aliases)."""
    s = symbol.upper().split(".")[0]
    aliases = {"M&M": "mm", "L&TFH": "ltfh", "BAJAJ-AUTO": "bajaj-auto"}
    return aliases.get(s, s.lower())


def parse_quarterly_shp(html: str) -> list[dict[str, Any]]:
    """Parse the FIRST table inside ``id="quarterly-shp"``.

    Returns one dict per quarter column:
    ``{pattern_date, promoter, fii, dii, government, public,
    n_shareholders, raw}``. Returns [] on any structural surprise —
    never invents rows.
    """
    i = html.find('id="quarterly-shp"')
    if i < 0:
        return []
    # the quarterly table is the first <table> after the marker; the
    # yearly table follows it, so bound the slice at the next table end
    seg = html[i:i + 120_000]
    tstart = seg.find("<table")
    if tstart < 0:
        return []
    tend = seg.find("</table>", tstart)
    if tend < 0:
        return []
    table = seg[tstart:tend]

    # header: th cells carry data-date-key="YYYY-MM-DD"
    head = table[table.find("<thead"):table.find("</thead>") + 8]
    dates = _DATE_KEY_RE.findall(head)
    if not dates:
        return []

    # collect labelled rows
    grid: dict[str, list[str]] = {}
    ncols = len(dates)
    for tr in _TR_RE.findall(table):
        tds = _TD_RE.findall(tr)
        if len(tds) != ncols + 1:
            continue
        label = (re.sub(r"\s+", " ", _text(tds[0])).split("+")[0]
                 .strip().lower())
        vals = [_text(t) for t in tds[1:]]
        if label == "no. of shareholders":
            grid["__shareholders__"] = vals
            continue
        field = _ROW_MAP.get(label)
        if field is None:
            continue
        grid[field] = vals
    if "promoter" not in grid:
        return []

    rows: list[dict[str, Any]] = []
    for idx, d in enumerate(dates):
        def _pct(field: str) -> float | None:
            vals = grid.get(field)
            if not vals or idx >= len(vals):
                return None
            m = _PCT_RE.search(vals[idx])
            return float(m.group(1).replace(",", "")) if m else None

        sh = grid.get("__shareholders__") or []
        n_sh = None
        if idx < len(sh):
            digits = re.sub(r"[^\d]", "", sh[idx])
            n_sh = int(digits) if digits else None
        raw = {("public_retail" if f == "public" else f):
               (grid.get(f) or [None] * ncols)[idx]
               for f in list(_ROW_MAP.values()) + ["__shareholders__"]}
        rows.append({
            "pattern_date": d,
            "promoter": _pct("promoter"),
            "fii": _pct("fii"),
            "dii": _pct("dii"),
            "government": _pct("government"),
            "public": _pct("public"),
            "n_shareholders": n_sh,
            "raw": raw,
        })
    return rows


def screener_shareholding(symbol: str) -> ProviderResult:
    """Quarterly SHP detail for one symbol via screener.in.

    ``symbol`` may be a bare NSE symbol or a yf-style ``X.NS``.
    """
    url = BASE.format(slug=_slug(symbol))
    try:
        r = requests.get(url, headers=UA, timeout=TIMEOUT)
        r.raise_for_status()
    except Exception as exc:  # noqa: BLE001
        return ProviderResult(ok=False, source="screener.in.shp",
                              error=str(exc)[:200],
                              retrieved_at=_utcnow())
    rows = parse_quarterly_shp(r.text)
    if not rows:
        return ProviderResult(ok=False, source="screener.in.shp",
                              error="no quarterly SHP table parsed",
                              retrieved_at=_utcnow())
    return ProviderResult(ok=True, source="screener.in.shp",
                          data=rows, retrieved_at=_utcnow(),
                          meta={"count": len(rows), "url": url})


_TOP_RATIOS_RE = re.compile(r'id="top-ratios"[^>]*>(.*?)</ul>', re.S)
_LI_RE = re.compile(r"<li[^>]*>(.*?)</li>", re.S)
_NUM_RE = re.compile(r"(-?[\d,]+(?:\.\d+)?)")
_SEC_LINK_RE = re.compile(r'href="/market/[^"]+"[^>]*>([^<]+)<')


def parse_top_ratios(html: str) -> dict[str, Any]:
    """Parse Screener.in #top-ratios & sector breadcrumbs."""
    out: dict[str, Any] = {}
    m = _TOP_RATIOS_RE.search(html or "")
    if m:
        for li in _LI_RE.findall(m.group(1)):
            txt = re.sub(r"\s+", " ", _text(li)).strip()
            low = txt.lower()
            nm = _NUM_RE.search(txt.replace("₹", ""))
            if not nm:
                continue
            try:
                val = float(nm.group(1).replace(",", ""))
            except ValueError:
                continue
            if "market cap" in low:
                # Screener reports Market Cap in ₹ Cr. -> convert to INR (Cr * 1e7)
                out["market_cap"] = val * 1e7
            elif "stock p/e" in low:
                out["pe_ratio"] = val
            elif "book value" in low:
                out["book_value"] = val
            elif "dividend yield" in low:
                out["dividend_yield"] = val / 100.0
            elif low.startswith("roce"):
                out["roce"] = val / 100.0
            elif low.startswith("roe"):
                out["roe"] = val / 100.0
    links = [unescape(x).strip() for x in _SEC_LINK_RE.findall(html or "") if x.strip()]
    if links:
        out["sector"] = links[0]
        if len(links) > 1:
            out["industry"] = links[-1]
    return out


def screener_fundamentals(symbol: str) -> ProviderResult:
    """Fetch top-ratios & sector/industry from Screener.in for an IN symbol."""
    slug = _slug(symbol)
    for url in (BASE.format(slug=slug), f"https://www.screener.in/company/{slug}/"):
        try:
            r = requests.get(url, headers=UA, timeout=TIMEOUT)
            if r.status_code == 404:
                continue
            r.raise_for_status()
            parsed = parse_top_ratios(r.text)
            if parsed:
                return ProviderResult(
                    ok=True, source="screener.in", data=parsed,
                    retrieved_at=_utcnow(), meta={"url": url},
                )
        except Exception as exc:  # noqa: BLE001
            err = str(exc)[:200]
            continue
    return ProviderResult(ok=False, source="screener.in",
                          error="no fundamental ratios parsed",
                          retrieved_at=_utcnow())


__all__ = ["screener_shareholding", "parse_quarterly_shp",
           "screener_fundamentals", "parse_top_ratios"]
