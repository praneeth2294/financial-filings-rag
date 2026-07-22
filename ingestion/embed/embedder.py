"""
embedder.py — self-hosted embeddings via sentence-transformers (BGE-small).

Two entry points because retrieval quality improves when the QUERY is prefixed with a
special instruction while PASSAGES are embedded as-is (a BGE-v1.5 convention).
Vectors are L2-normalized so cosine similarity == dot product.
"""

from functools import lru_cache

from sentence_transformers import SentenceTransformer

from config import DEVICE, EMBED_MODEL, QUERY_INSTRUCTION


@lru_cache(maxsize=1)
def _model() -> SentenceTransformer:
    # first call downloads the model (~130 MB) and caches it locally
    return SentenceTransformer(EMBED_MODEL, device=DEVICE)


def embed_passages(texts: list[str]) -> list[list[float]]:
    vecs = _model().encode(texts, normalize_embeddings=True, batch_size=64,
                           show_progress_bar=len(texts) > 200)
    return [v.tolist() for v in vecs]


def embed_query(text: str) -> list[float]:
    vec = _model().encode(QUERY_INSTRUCTION + text, normalize_embeddings=True)
    return vec.tolist()
