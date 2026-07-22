"""
rerank.py — cross-encoder reranking (design §4 step 6; the "Rerank: Top N -> Top K" box).

The distinction that matters (RAG_CONCEPTS_EXPLAINED §7b):
  - our EMBEDDING model is a BI-ENCODER: it encodes the query and each chunk SEPARATELY, so
    chunk vectors can be precomputed. Fast over millions of chunks, but a coarse judge — it
    never sees the query and the chunk together.
  - a RERANKER is a CROSS-ENCODER: it feeds (query, chunk) through the model JOINTLY and
    outputs one relevance score. Far more accurate, but it can't be precomputed — so we only
    run it on a small shortlist.

Hence the two-stage pattern: retrieve many fast (hybrid + RRF), then rerank a few accurately.
Self-hosted, consistent with our "no managed APIs" decision.
"""

from functools import lru_cache

from config import DEVICE, RERANK_MODEL


@lru_cache(maxsize=1)
def _model():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(RERANK_MODEL, device=DEVICE)


def rerank(query: str, chunks: list[dict], top_k: int) -> list[dict]:
    """Re-score (query, chunk) pairs jointly and return the best `top_k`."""
    if not chunks:
        return []
    pairs = [(query, c["text"]) for c in chunks]
    scores = _model().predict(pairs)
    for c, s in zip(chunks, scores):
        c["rerank_score"] = float(s)
    return sorted(chunks, key=lambda c: c["rerank_score"], reverse=True)[:top_k]
