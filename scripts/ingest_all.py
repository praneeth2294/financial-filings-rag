"""
ingest_all.py — ingest every filing in the registry, production-grade.

Implements the ingestion properties from the design doc:
  - IDEMPOTENT     : deterministic point IDs + per-doc delete-then-upsert (no duplicates)
  - CHECKPOINTED   : a manifest records what's done; an interrupted run RESUMES instead of
                     restarting. A filing is re-ingested only if the document or the config
                     (chunker / chunk size / embedding model) changed.
  - FAULT TOLERANT : one bad filing is caught, sent to a dead-letter list, and the run
                     continues instead of dying.
  - OBSERVABLE     : per-filing timing + counts, and a summary of ok/skipped/failed.

Usage:
  uv run python scripts/ingest_all.py            # resume (skips unchanged filings)
  uv run python scripts/ingest_all.py --reset    # wipe the collection and rebuild from scratch
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import (CHUNK_CHARS, CHUNKER, CONTEXT_PREFIX, DATA_DIR, EMBED_MODEL,  # noqa: E402
                    PDF_DIR, REGISTRY_FILE)
from ingestion import manifest as mf  # noqa: E402
from ingestion.index import qdrant_store  # noqa: E402
from ingestion.pipeline import ingest_filing  # noqa: E402

DEAD_LETTER = DATA_DIR / "ingest_failures.json"


def main() -> None:
    reset = "--reset" in sys.argv
    registry = json.loads(REGISTRY_FILE.read_text(encoding="utf-8"))
    doc_ids = [e["doc_id"] for e in registry]

    print(f"config: chunker={CHUNKER} chunk_chars={CHUNK_CHARS} "
          f"context_prefix={CONTEXT_PREFIX} model={EMBED_MODEL}")
    print(f"config signature: {mf.config_signature()}")

    if reset:
        print("--reset: wiping collection and manifest")
        qdrant_store.recreate_collection()
        manifest = {}
    else:
        qdrant_store.ensure_collection()
        manifest = mf.load()

    t0 = time.time()
    ok = skipped = failed = 0
    total_chunks = 0
    failures = []

    for i, doc_id in enumerate(doc_ids, 1):
        pdf_path = PDF_DIR / f"{doc_id}.pdf"
        tag = f"[{i:2}/{len(doc_ids)}] {doc_id:24}"

        if not reset and mf.is_current(manifest, doc_id, pdf_path):
            skipped += 1
            print(f"{tag} SKIP (already current)")
            continue

        t1 = time.time()
        try:
            n = ingest_filing(doc_id)          # deletes old chunks, then upserts new ones
            mf.record(manifest, doc_id, pdf_path, n)
            mf.save(manifest)                  # checkpoint after EVERY filing -> resumable
            ok += 1
            total_chunks += n
            print(f"{tag} ok   {n:4} chunks  {time.time() - t1:5.1f}s")
        except Exception as exc:               # fault tolerance: don't kill the whole run
            failed += 1
            failures.append({"doc_id": doc_id, "error": f"{type(exc).__name__}: {exc}"})
            print(f"{tag} FAIL {type(exc).__name__}: {exc}")

    if failures:
        DEAD_LETTER.write_text(json.dumps(failures, indent=2), encoding="utf-8")

    print(f"\nSummary: {ok} ingested, {skipped} skipped, {failed} failed "
          f"in {time.time() - t0:.0f}s ({total_chunks} new chunks)")
    print(f"Qdrant holds {qdrant_store.count()} points.")
    if failures:
        print(f"Failures written to {DEAD_LETTER}")
    qdrant_store.close()


if __name__ == "__main__":
    main()
