"""
pipeline.py — the reusable ingestion pipeline for one filing.

  parse (text) -> naive chunks -> BGE embeddings -> Qdrant upsert

Used by both scripts/ingest_one.py and scripts/ingest_all.py. Point IDs are DETERMINISTIC
UUIDs derived from (doc_id, chunk_index), so:
  - different documents never collide (fixes the per-doc index clash), and
  - re-ingesting a filing overwrites its own points instead of duplicating (idempotent).
"""

import json
import uuid
from functools import lru_cache

from config import CHUNKER, CLEAN_TEXT, PDF_DIR, REGISTRY_FILE, USE_SPARSE
from ingestion.chunk.naive import chunk_pages
from ingestion.chunk.structured import chunk_pages_structured
from ingestion.clean.text_clean import clean_pages
from ingestion.embed.embedder import embed_passages
from ingestion.embed.sparse import embed_passages_sparse
from ingestion.index import qdrant_store
from ingestion.parse.pdf_text import parse_pdf

_NAMESPACE = uuid.UUID("00000000-0000-0000-0000-0000feedface")


def point_id(doc_id: str, chunk_index: int) -> str:
    return str(uuid.uuid5(_NAMESPACE, f"{doc_id}:{chunk_index}"))


@lru_cache(maxsize=1)
def _registry() -> dict[str, dict]:
    reg = json.loads(REGISTRY_FILE.read_text(encoding="utf-8"))
    return {e["doc_id"]: e for e in reg}


def _company_names() -> dict[str, str]:
    return {k: v["company"] for k, v in _registry().items()}


def _doc_metadata(doc_id: str) -> dict:
    """Document-level payload fields the design calls for (used for FILTERED retrieval).

    The audit found these were lost when we reverted to the naive chunker, which made
    `company=AAPL AND fiscal_year=2023` filtering impossible. Attached here in the pipeline
    so every chunker gets them.
    """
    e = _registry().get(doc_id, {})
    return {
        "company": e.get("ticker"),
        "company_name": e.get("company"),
        "fiscal_year": e.get("fiscal_year"),
        "filing_type": e.get("form"),
        "filing_date": e.get("filing_date"),
        "period_end_date": e.get("period_end_date"),
    }


def ingest_filing(doc_id: str) -> int:
    """Parse -> chunk (per config.CHUNKER) -> embed -> upsert one filing. Returns chunk count."""
    pdf_path = PDF_DIR / f"{doc_id}.pdf"
    if not pdf_path.exists():
        raise FileNotFoundError(pdf_path)

    pages = parse_pdf(pdf_path)
    if CLEAN_TEXT:
        pages = clean_pages(pages)   # Stage 2: strip page furniture, fix hyphenation
    if CHUNKER == "structured":
        company = _company_names().get(doc_id, doc_id)
        chunks = chunk_pages_structured(doc_id, pages, company)
    else:
        chunks = chunk_pages(doc_id, pages)

    texts = [c.text for c in chunks]
    vectors = embed_passages(texts)                      # dense (meaning)
    sparse = embed_passages_sparse(texts) if USE_SPARSE else None   # BM25 (keywords)

    # Document versioning: drop this filing's previous chunks before writing the new ones,
    # so a changed doc (or a chunk-size change producing fewer chunks) leaves nothing stale.
    qdrant_store.delete_by_doc(doc_id)
    doc_meta = _doc_metadata(doc_id)   # company / fiscal_year / filing_type ... for filtering
    qdrant_store.upsert(
        ids=[point_id(doc_id, c.chunk_index) for c in chunks],
        vectors=vectors,
        payloads=[{"doc_id": c.doc_id, "chunk_index": c.chunk_index,
                   "pdf_page": c.pdf_page, "printed_page": c.printed_page,
                   "text": c.text, **doc_meta, **c.meta} for c in chunks],
        sparse=sparse,
    )
    return len(chunks)
