"""
metrics.py — retrieval metrics for the golden dataset.

We measure "answer-in-context recall": did retrieval surface a chunk FROM THE RIGHT DOCUMENT
that actually CONTAINS the gold answer? This is more meaningful than page-matching (and works
even though most filings' printed page numbers aren't reliably extractable yet).

  - Recall@K : 1 if a correct-evidence chunk appears in the top-K, else 0
  - MRR      : 1 / (rank of the first correct-evidence chunk), else 0
"""


def _norm(s: str) -> str:
    """Normalize for substring matching: drop spaces and $ so '$ 96,995' == '96,995'."""
    return s.replace(" ", "").replace("$", "").replace(" ", "").lower()


def is_evidence(chunk: dict, source_doc: str, target: str) -> bool:
    """True if this chunk is from the right doc AND contains the gold answer string."""
    if chunk.get("doc_id") != source_doc:
        return False
    return _norm(target) in _norm(chunk.get("text", ""))


def first_hit_rank(chunks: list[dict], source_doc: str, target: str) -> int | None:
    """1-based rank of the first correct-evidence chunk, or None if absent."""
    for i, ch in enumerate(chunks, 1):
        if is_evidence(ch, source_doc, target):
            return i
    return None


def recall_at_k(rank: int | None, k: int) -> int:
    return 1 if rank is not None and rank <= k else 0


def reciprocal_rank(rank: int | None) -> float:
    return 1.0 / rank if rank else 0.0
