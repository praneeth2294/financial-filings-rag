"""
cache.py — semantic cache (design §2.5).

Not a plain key-value cache: "What was Apple's net income in FY2023?" and "Apple FY2023 net
income?" are different strings but the SAME question. We embed the query and treat a stored
entry as a hit when cosine similarity exceeds a threshold.

Why it matters at 10k users: the design expects a 30-50% hit rate, and a hit costs ~0ms instead
of ~11s of GPU generation.

Scope note: this is an in-process cache, which is correct for a single API replica. With
multiple replicas it becomes Redis (Sprint 6 infra) so the cache is shared.

SAFETY: the cache key includes the corpus version (chunk count) so re-ingesting the corpus
invalidates stale answers. If per-user access control is added, the user's permission scope
MUST become part of the key too, or one user could be served another's authorised answer.
"""

import threading
import time

import numpy as np

from config import SEMANTIC_CACHE_MAX, SEMANTIC_CACHE_THRESHOLD, SEMANTIC_CACHE_TTL


class SemanticCache:
    def __init__(self, threshold: float = SEMANTIC_CACHE_THRESHOLD,
                 max_items: int = SEMANTIC_CACHE_MAX, ttl_s: int = SEMANTIC_CACHE_TTL):
        self.threshold = threshold
        self.max_items = max_items
        self.ttl_s = ttl_s
        self._vecs: list[np.ndarray] = []
        self._entries: list[dict] = []
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def _expired(self, entry: dict) -> bool:
        return (time.time() - entry["ts"]) > self.ttl_s

    def get(self, qvec: list[float], corpus_version: str) -> dict | None:
        v = np.asarray(qvec, dtype=np.float32)
        with self._lock:
            best_i, best_sim = -1, -1.0
            for i, (stored, entry) in enumerate(zip(self._vecs, self._entries)):
                if entry["corpus_version"] != corpus_version or self._expired(entry):
                    continue
                sim = float(np.dot(v, stored))   # vectors are L2-normalised -> dot == cosine
                if sim > best_sim:
                    best_i, best_sim = i, sim
            if best_i >= 0 and best_sim >= self.threshold:
                self.hits += 1
                return {**self._entries[best_i]["payload"], "cache_similarity": round(best_sim, 4)}
        self.misses += 1
        return None

    def put(self, qvec: list[float], corpus_version: str, payload: dict) -> None:
        with self._lock:
            self._vecs.append(np.asarray(qvec, dtype=np.float32))
            self._entries.append({"ts": time.time(), "corpus_version": corpus_version,
                                  "payload": payload})
            if len(self._entries) > self.max_items:      # simple FIFO eviction
                self._vecs.pop(0)
                self._entries.pop(0)

    def stats(self) -> dict:
        total = self.hits + self.misses
        return {"size": len(self._entries), "hits": self.hits, "misses": self.misses,
                "hit_rate": round(self.hits / total, 3) if total else 0.0}


cache = SemanticCache()
