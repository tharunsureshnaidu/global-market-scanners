"""Worker 8 — company-document worker.

Tracks IR/regulatory documents (annual reports, investor presentations,
filing exhibits) referenced by events/filings and stores metadata + local
copies where publicly downloadable. PDF text extraction is best-effort
(pypdf optional); without it we keep the file and metadata.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import requests

from apex.config import SETTINGS
from apex.db import SessionLocal
from apex.logging import get_logger
from apex.models import Document
from apex.workers.base import Schedule, Worker

log = get_logger("apex.workers.documents")

from apex.connectors.us import EDGAR_HEADERS as _EDGAR_HEADERS
UA = {"User-Agent": _EDGAR_HEADERS["User-Agent"]}
MAX_BYTES = 25 * 1024 * 1024  # 25MB cap per document


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def fetch_document(url: str, kind: str, source: str,
                   security_id: str | None = None,
                   title: str = "") -> Document | None:
    """Download one public document; store under data/documents/."""
    try:
        r = requests.get(url, headers=UA, timeout=60, stream=True)
        r.raise_for_status()
        ctype = r.headers.get("content-type", "")
        if "html" in ctype and not url.lower().endswith((".pdf", ".htm")):
            return None  # not a document
        data = r.content[:MAX_BYTES]
        ext = ".pdf" if "pdf" in ctype or url.lower().endswith(".pdf") else ".bin"
        fname = f"{security_id or 'misc'}_{abs(hash(url))}{ext}"
        path = SETTINGS.doc_dir / fname
        path.write_bytes(data)
        return Document(
            security_id=security_id, kind=kind, source=source, url=url[:1000],
            title=title[:500], retrieved_at=_utcnow(),
            content_hash=__import__("hashlib").sha256(data).hexdigest(),
            storage_path=str(path), raw={"content_type": ctype,
                                         "bytes": len(data)},
        )
    except Exception as exc:  # noqa: BLE001
        log.warning("doc_fetch_failed", url=url[:120], error=str(exc)[:200])
        return None


class DocumentWorker(Worker):
    name = "company_documents"
    description = "Fetch + index company/IR/regulatory documents"
    schedule = Schedule(kind="interval", seconds=7200)

    def run(self) -> None:
        # Phase 1: index document URLs already discovered (news attachments,
        # EDGAR primary docs) that aren't stored yet. Phase 2 (deeper IR
        # crawling) plugs in via additional CollectTargets.
        fetched = 0
        with SessionLocal() as s:
            # EDGAR filings we surfaced as news items carry Archives URLs.
            from apex.models import NewsItem

            rows = s.query(NewsItem).filter(
                NewsItem.feed == "sec-edgar",
                NewsItem.url.like("%sec.gov/Archives%"),
            ).limit(50).all()
            urls = [(r.url, r.title) for r in rows]
        for url, title in urls:
            if self.stop_requested:
                break
            exists = False
            with SessionLocal() as s:
                exists = s.query(Document).filter(Document.url == url).first() is not None
            if exists:
                continue
            doc = fetch_document(url, kind="sec_filing", source="sec-edgar",
                                 title=title)
            if doc:
                with SessionLocal() as s:
                    s.add(doc)
                    s.commit()
                fetched += 1
        self.checkpoint("last", {"fetched": fetched})
        self.logger.info("documents_run", fetched=fetched)
