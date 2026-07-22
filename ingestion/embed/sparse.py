"""
sparse.py — BM25 sparse vectors (the "keyword" half of hybrid retrieval).

Why we need this alongside dense embeddings (see RAG_CONCEPTS_EXPLAINED §5-6):
dense search matches MEANING, so it finds "net income" when you ask about "earnings" — but it
smears exact tokens. BM25 matches WORDS, so it nails exact line-item names, tickers and
figures. They fail in opposite ways, which is precisely why we run both and fuse them.

We use fastembed's BM25 (Qdrant's own library) so the sparse vectors are stored natively in
Qdrant as a second named vector on the same point.

Note BM25 is a STATISTICAL model, not a neural one: `passage_embed` computes term frequencies
and `query_embed` weights query terms — different calls, as the library intends.
"""

from functools import lru_cache

from fastembed import SparseTextEmbedding

MODEL_NAME = "Qdrant/bm25"


@lru_cache(maxsize=1)
def _model() -> SparseTextEmbedding:
    return SparseTextEmbedding(model_name=MODEL_NAME)


def embed_passages_sparse(texts: list[str]) -> list[tuple[list[int], list[float]]]:
    """Return (indices, values) pairs — Qdrant's sparse vector format."""
    return [(e.indices.tolist(), e.values.tolist())
            for e in _model().passage_embed(texts)]


def embed_query_sparse(text: str) -> tuple[list[int], list[float]]:
    e = next(iter(_model().query_embed(text)))
    return e.indices.tolist(), e.values.tolist()
