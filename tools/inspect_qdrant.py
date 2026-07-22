"""
inspect_qdrant.py — peek inside our Qdrant store to see how a chunk is actually stored.

Shows: the collection config (vector size + distance), how many points, and a couple of
example points (id + the meaning-vector + the payload/metadata).

Run:  uv run python tools/inspect_qdrant.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import COLLECTION  # noqa: E402
from ingestion.index import qdrant_store  # noqa: E402


def main() -> None:
    c = qdrant_store.client()

    info = c.get_collection(COLLECTION)
    params = info.config.params.vectors
    print("=== COLLECTION CONFIG ===")
    print(f"  name            : {COLLECTION}")
    print(f"  vector size     : {params.size}   (numbers per chunk)")
    print(f"  distance metric : {params.distance}")
    print(f"  points stored   : {c.count(collection_name=COLLECTION).count}")

    def safe(s):  # Windows console can't print some unicode; make it printable
        return str(s).encode("ascii", "replace").decode("ascii")

    # pull a handful of points WITH their vectors; show ones that have real text
    points, _ = c.scroll(collection_name=COLLECTION, limit=60,
                         with_payload=True, with_vectors=True)
    shown_count = 0
    for p in points:
        if len(p.payload.get("text", "")) < 300:   # skip near-empty (cover) pages
            continue
        vec = p.vector
        print("\n=== EXAMPLE STORED POINT ===")
        print(f"  id            : {p.id}")
        print(f"  vector (dim {len(vec)}) first 8 of {len(vec)} numbers:")
        print(f"     {[round(x, 4) for x in vec[:8]]} ...")
        print("  payload (the metadata + text we attached):")
        for k, v in p.payload.items():
            shown = (v[:220] + " ...") if isinstance(v, str) and len(v) > 220 else v
            print(f"     {k:12}: {safe(shown)}")
        shown_count += 1
        if shown_count >= 2:
            break

    qdrant_store.close()


if __name__ == "__main__":
    main()
