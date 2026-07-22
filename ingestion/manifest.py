"""
manifest.py — ingestion CHECKPOINTING.

Records what has already been ingested so a crashed or interrupted run RESUMES instead of
starting over. Each entry is keyed by doc_id and stores:
  - the PDF's content hash  -> re-ingest if the source document changed
  - a config signature      -> re-ingest if chunker / chunk size / embedding model changed
  - chunk count + timestamp -> for reporting

A filing is skipped only when BOTH the document and the config are unchanged; otherwise it is
re-ingested (and its old chunks deleted first, see qdrant_store.delete_by_doc).
"""

import hashlib
import json
from datetime import datetime
from pathlib import Path

from config import (CHUNK_CHARS, CHUNK_OVERLAP, CHUNKER, CLEAN_TEXT, CONTEXT_PREFIX,
                    DATA_DIR, EMBED_MODEL, PARSER_VERSION)

MANIFEST_FILE = DATA_DIR / "ingest_manifest.json"


def config_signature() -> str:
    """A short hash of every setting that changes the produced chunks/vectors."""
    sig = (f"parser{PARSER_VERSION}|{CHUNKER}|{CHUNK_CHARS}|{CHUNK_OVERLAP}"
           f"|{CONTEXT_PREFIX}|{CLEAN_TEXT}|{EMBED_MODEL}")
    return hashlib.sha256(sig.encode()).hexdigest()[:12]


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def load() -> dict:
    if MANIFEST_FILE.exists():
        return json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))
    return {}


def save(manifest: dict) -> None:
    MANIFEST_FILE.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_FILE.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def is_current(manifest: dict, doc_id: str, pdf_path: Path) -> bool:
    """True if this filing is already ingested with the same document AND same config."""
    entry = manifest.get(doc_id)
    if not entry:
        return False
    return (entry.get("config_signature") == config_signature()
            and entry.get("pdf_hash") == file_hash(pdf_path))


def record(manifest: dict, doc_id: str, pdf_path: Path, chunk_count: int) -> None:
    manifest[doc_id] = {
        "pdf_hash": file_hash(pdf_path),
        "config_signature": config_signature(),
        "chunks": chunk_count,
        "ingested_at": datetime.now().isoformat(timespec="seconds"),
        "chunker": CHUNKER, "chunk_chars": CHUNK_CHARS,
        "context_prefix": CONTEXT_PREFIX, "embed_model": EMBED_MODEL,
    }
