"""
qdrant_store.py — Qdrant access layer.

Each point carries TWO vectors (design §3.1):
  - "dense"  : BGE embedding, cosine, HNSW  -> semantic match
  - "sparse" : BM25                          -> exact keyword match
Hybrid search queries both and fuses them with RRF **server-side** (Qdrant's Query API), which
is exactly the "Rank Fusion" box from the course PDF.

Connection is environment-driven: QDRANT_URL points at the Docker server (default);
QDRANT_URL=local uses the embedded fallback.
"""

from functools import lru_cache

from qdrant_client import QdrantClient
from qdrant_client.models import (Distance, FieldCondition, Filter, FilterSelector, Fusion,
                                  FusionQuery, MatchAny, MatchValue, PointStruct,
                                  Prefetch, SparseIndexParams, SparseVector,
                                  SparseVectorParams, VectorParams)

from config import COLLECTION, EMBED_DIM, QDRANT_LOCAL_PATH, QDRANT_URL

DENSE = "dense"
SPARSE = "sparse"


@lru_cache(maxsize=1)
def client() -> QdrantClient:
    if QDRANT_URL == "local":
        QDRANT_LOCAL_PATH.mkdir(parents=True, exist_ok=True)
        return QdrantClient(path=str(QDRANT_LOCAL_PATH))
    return QdrantClient(url=QDRANT_URL)


def _vectors_config():
    return {DENSE: VectorParams(size=EMBED_DIM, distance=Distance.COSINE)}


def _sparse_config():
    return {SPARSE: SparseVectorParams(index=SparseIndexParams())}


def recreate_collection() -> None:
    """Create (or RESET) the collection with named dense + sparse vectors."""
    client().recreate_collection(
        collection_name=COLLECTION,
        vectors_config=_vectors_config(),
        sparse_vectors_config=_sparse_config(),
    )


def ensure_collection() -> None:
    c = client()
    if not c.collection_exists(COLLECTION):
        c.create_collection(collection_name=COLLECTION,
                            vectors_config=_vectors_config(),
                            sparse_vectors_config=_sparse_config())


def upsert(ids: list, vectors: list[list[float]], payloads: list[dict],
           sparse: list[tuple[list[int], list[float]]] | None = None) -> None:
    points = []
    for i, (pid, vec, payload) in enumerate(zip(ids, vectors, payloads)):
        vector_part = {DENSE: vec}
        if sparse is not None:
            idx, val = sparse[i]
            vector_part[SPARSE] = SparseVector(indices=idx, values=val)
        points.append(PointStruct(id=pid, vector=vector_part, payload=payload))
    client().upsert(collection_name=COLLECTION, points=points)


def build_filter(filters: dict | None, allowed_companies: list[str] | None = None) -> Filter | None:
    """Build a Qdrant payload filter from query filters + the caller's PERMISSION scope.

    `filters` narrows by intent ({'company': 'GOOGL', 'fiscal_year': 2023}).
    `allowed_companies` restricts by entitlement — applied INSIDE the search so a user can
    never receive, rank against, or even count documents they are not cleared to see.
    Post-filtering results would leak existence; this does not.
    """
    must = []
    for k, v in (filters or {}).items():
        must.append(FieldCondition(key=k, match=MatchValue(value=v)))
    if allowed_companies is not None:
        must.append(FieldCondition(key="company", match=MatchAny(any=allowed_companies)))
    return Filter(must=must) if must else None


def search(vector: list[float], limit: int, filters: dict | None = None,
           allowed_companies: list[str] | None = None) -> list[dict]:
    """Dense-only search (Sprint 1 behaviour, kept for comparison)."""
    resp = client().query_points(collection_name=COLLECTION, query=vector, using=DENSE,
                                 limit=limit,
                                 query_filter=build_filter(filters, allowed_companies))
    return [{"score": h.score, **h.payload} for h in resp.points]


def hybrid_search(dense_vec: list[float], sparse_vec: tuple[list[int], list[float]],
                  limit: int, filters: dict | None = None,
                  prefetch_limit: int = 50,
                  allowed_companies: list[str] | None = None) -> list[dict]:
    """Dense + BM25 in parallel, merged with Reciprocal Rank Fusion (server-side).

    prefetch_limit is the "top N" each retriever contributes before fusion (design: ~50).
    """
    qf = build_filter(filters, allowed_companies)
    idx, val = sparse_vec
    resp = client().query_points(
        collection_name=COLLECTION,
        prefetch=[
            Prefetch(query=dense_vec, using=DENSE, limit=prefetch_limit, filter=qf),
            Prefetch(query=SparseVector(indices=idx, values=val), using=SPARSE,
                     limit=prefetch_limit, filter=qf),
        ],
        query=FusionQuery(fusion=Fusion.RRF),   # <- Reciprocal Rank Fusion
        limit=limit,
        query_filter=qf,
    )
    return [{"score": h.score, **h.payload} for h in resp.points]


def delete_by_doc(doc_id: str) -> None:
    """Remove all points for one document (document versioning)."""
    client().delete(
        collection_name=COLLECTION,
        points_selector=FilterSelector(filter=Filter(must=[
            FieldCondition(key="doc_id", match=MatchValue(value=doc_id))
        ])),
    )


def count() -> int:
    return client().count(collection_name=COLLECTION).count


def close() -> None:
    if client.cache_info().currsize:
        client().close()
        client.cache_clear()
