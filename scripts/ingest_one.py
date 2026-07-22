"""
ingest_one.py — ingest ONE filing (resets the collection to just that filing).

Usage:
  uv run python scripts/ingest_one.py                 # default: AAPL_10-K_FY2023
  uv run python scripts/ingest_one.py MSFT_10-K_FY2023

For the full corpus use scripts/ingest_all.py instead.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ingestion.index import qdrant_store  # noqa: E402
from ingestion.pipeline import ingest_filing  # noqa: E402


def main() -> None:
    doc_id = sys.argv[1] if len(sys.argv) > 1 else "AAPL_10-K_FY2023"
    print(f"Ingesting {doc_id} (resetting collection) ...")
    qdrant_store.recreate_collection()
    n = ingest_filing(doc_id)
    print(f"Done. Qdrant now holds {qdrant_store.count()} chunks for {doc_id}.")
    qdrant_store.close()


if __name__ == "__main__":
    main()
