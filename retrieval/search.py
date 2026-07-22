"""
search.py — retrieval with graceful degradation.

The designed path (design §4 steps 3-6):
    query -> detect {company, fiscal_year} filter
          -> DENSE (meaning)   top-50  ┐
          -> SPARSE BM25 (words) top-50 ┘ -> RRF fusion -> top-N
          -> cross-encoder rerank -> top-k

FAILURE POLICY (design §7 item 6): a degraded answer beats a 500. Each optional stage is
wrapped so that if it fails we fall back to the next-best thing and keep serving:
    reranker down -> return the fused order
    sparse/BM25 down -> dense-only search
    filter too strict (no hits) -> retry unfiltered
Only a total vector-store failure propagates, because without it there is nothing to answer from.
"""

import logging

from config import (HYBRID_PREFETCH, RERANK_CANDIDATES, TOP_K, USE_FILTERS, USE_RERANK,
                    USE_SPARSE)
from ingestion.embed.embedder import embed_query
from ingestion.index import qdrant_store
from retrieval.query_filters import extract_filters

log = logging.getLogger(__name__)


def _dense(qvec, limit, filters, allowed):
    return qdrant_store.search(qvec, limit=limit, filters=filters, allowed_companies=allowed)


def _hybrid(query, qvec, limit, filters, allowed):
    """Dense + BM25 + RRF; degrade to dense-only if the sparse path fails."""
    try:
        from ingestion.embed.sparse import embed_query_sparse
        return qdrant_store.hybrid_search(qvec, embed_query_sparse(query), limit=limit,
                                          filters=filters, prefetch_limit=HYBRID_PREFETCH,
                                          allowed_companies=allowed)
    except Exception as exc:
        log.warning("sparse/hybrid retrieval failed (%s) — falling back to dense", exc)
        return _dense(qvec, limit, filters, allowed)


def retrieve(query: str, k: int = TOP_K, use_filters: bool | None = None,
             use_sparse: bool | None = None, use_rerank: bool | None = None,
             allowed_companies: list[str] | None = None) -> list[dict]:
    """Return the top-k chunks (score + text + citation metadata)."""
    filters_on = USE_FILTERS if use_filters is None else use_filters
    sparse_on = USE_SPARSE if use_sparse is None else use_sparse
    rerank_on = USE_RERANK if use_rerank is None else use_rerank
    filters = extract_filters(query) if filters_on else {}

    # retrieve MANY fast, then rerank FEW accurately
    fetch = max(k, RERANK_CANDIDATES) if rerank_on else k

    qvec = embed_query(query)
    hits = (_hybrid(query, qvec, fetch, filters, allowed_companies) if sparse_on
            else _dense(qvec, fetch, filters, allowed_companies))

    # A query filter that matches nothing is worse than no filter: retry without it.
    # NOTE: allowed_companies is NEVER relaxed — permissions are not a heuristic.
    if not hits and filters:
        log.info("filter %s returned no hits — retrying without query filters", filters)
        hits = (_hybrid(query, qvec, fetch, None, allowed_companies) if sparse_on
                else _dense(qvec, fetch, None, allowed_companies))

    if rerank_on and hits:
        try:
            from retrieval.rerank import rerank
            hits = rerank(query, hits, top_k=k)
        except Exception as exc:
            log.warning("reranker failed (%s) — serving fused order instead", exc)
    return hits[:k]
