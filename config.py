"""
Central configuration for the RAG pipeline. Import this from any module/script.

Design note: the vector store location is environment-driven so we can switch between
Qdrant's embedded local mode (skeleton default) and a real Qdrant server (Docker) without
changing code — just set QDRANT_URL.
"""

import os
from pathlib import Path

# This machine sits behind a TLS-inspection proxy whose root CA lives in the Windows
# cert store (not in certifi), so httpx-based downloads (huggingface_hub) fail SSL
# verification. truststore makes Python use the OS trust store, which has that root.
# Must run before any HTTPS call, so we do it here (config is imported everywhere first).
try:
    import truststore

    truststore.inject_into_ssl()
except Exception:  # truststore missing or non-Windows: fall back to default SSL
    pass

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

PROJECT_ROOT = Path(__file__).resolve().parent

# --- data locations ---
DATA_DIR = PROJECT_ROOT / "data"
PDF_DIR = DATA_DIR / "pdf_filings"
GOLDEN_FILE = DATA_DIR / "golden" / "golden.jsonl"
REGISTRY_FILE = DATA_DIR / "registry.json"

# --- vector store ---
# Production parity: we talk to the REAL Qdrant server (Docker) by default, so dev behaves
# like deployment. The embedded local mode is only a fallback — set QDRANT_URL=local to use it
# (e.g. offline, or before Docker is up). The server is the standard path.
QDRANT_URL = os.environ.get("QDRANT_URL", "http://localhost:6333")
QDRANT_LOCAL_PATH = DATA_DIR / "qdrant_local"
COLLECTION = "filings"

# --- embedding model (self-hosted via sentence-transformers) ---
# Env-overridable so we can run an eval-driven SWEEP without editing code.
EMBED_MODEL = os.environ.get("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
# vector size per model (needed to size the Qdrant collection)
_EMBED_DIMS = {"BAAI/bge-small-en-v1.5": 384, "BAAI/bge-base-en-v1.5": 768,
               "BAAI/bge-large-en-v1.5": 1024, "intfloat/e5-base-v2": 768}
EMBED_DIM = _EMBED_DIMS.get(EMBED_MODEL, 384)
# BGE-v1.5 retrieves better when the QUERY (not the passages) is prefixed with this.
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

# --- chunking (sweepable via env) ---
# Bump when parsing logic changes so the manifest re-ingests instead of skipping.
# v2 = printed-page resolution (monotonic candidates + gap interpolation).
PARSER_VERSION = "2"

# CHUNKER: "naive" (sliding window + overlap) or "structured" (line-aware + context prefix).
# WINNER per the Sprint 3 sweep: naive @ 1000 chars (MRR 0.457). The structured variants
# scored WORSE (0.358 without prefix, 0.244 with) — see SPRINT_3_INGESTION_HARDENING.md.
CHUNKER = os.environ.get("CHUNKER", "naive")
# Sweep result: 700 -> MRR 0.162, 1000 -> 0.457, 1400 -> 0.352. 1000 is near the peak.
CHUNK_CHARS = int(os.environ.get("CHUNK_CHARS", "1000"))   # target chunk size in characters
CHUNK_OVERLAP = int(os.environ.get("CHUNK_OVERLAP", "150"))  # overlap (naive chunker)
# structured chunker: prepend a per-page context header to each chunk? (sweep variable)
CONTEXT_PREFIX = os.environ.get("CONTEXT_PREFIX", "1") == "1"
# Stage 2 "Clean": strip repeated page headers/footers, fix hyphenation, normalize whitespace.
# DEFAULT OFF — measured and rejected. Boilerplate removal assumes a single-document corpus;
# ours is 5 near-identical companies x 5 years, so the repeated COMPANY NAME it strips
# ("alphabet inc.", "nvidia corporation and subsidiaries") is signal, not noise.
#   no-clean + filters : MRR 0.716   <-- winner
#   clean    + filters : MRR 0.509
# Document identity comes from payload metadata + filtering instead. CLEAN_TEXT=1 to re-test.
CLEAN_TEXT = os.environ.get("CLEAN_TEXT", "0") == "1"

# --- retrieval ---
TOP_K = 5
# Sprint 4: restrict search to the company/fiscal-year detected in the question.
# Measured: MRR 0.457 -> 0.716 with filters on. Sweepable via USE_FILTERS=0.
USE_FILTERS = os.environ.get("USE_FILTERS", "1") == "1"
# Sprint 4: BM25 sparse vectors + RRF hybrid fusion (dense + keyword).
USE_SPARSE = os.environ.get("USE_SPARSE", "1") == "1"
HYBRID_PREFETCH = int(os.environ.get("HYBRID_PREFETCH", "50"))  # top-N per retriever pre-fusion
# Sprint 4: cross-encoder reranking of the fused shortlist (retrieve many -> rerank few).
# Measured trade-off at TOP_K=5 (what the LLM actually receives):
#   no rerank            : MRR 0.846, Recall@5 0.889
#   bge-reranker @25     : MRR 0.670, Recall@5 1.000   (25 candidates lets weak
#                                                       reranker promote distractors)
#   bge-reranker @10     : MRR 0.787, Recall@5 1.000   <-- chosen
#   ms-marco     @10     : MRR 0.829, Recall@5 0.889
# MRR favours no-rerank, but the operative metric is "is the answer inside the K chunks the
# LLM sees". Only bge@10 reaches Recall@5 = 1.0 — full coverage in HALF the context.
USE_RERANK = os.environ.get("USE_RERANK", "1") == "1"
RERANK_MODEL = os.environ.get("RERANK_MODEL", "BAAI/bge-reranker-base")
RERANK_CANDIDATES = int(os.environ.get("RERANK_CANDIDATES", "10"))  # shortlist size to rerank

# --- compute device (shared by embedder, reranker and LLM) ---
def _auto_device() -> str:
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


DEVICE = os.environ.get("DEVICE") or _auto_device()

# --- generation (Sprint 5, self-hosted) ---
# Backend: "local" = self-hosted transformers (default, no data leaves the machine),
# "openai" = any OpenAI-compatible /chat/completions endpoint (set OPENAI_API_KEY, and
# LLM_BASE_URL to target Azure/Together/vLLM/Ollama instead of OpenAI).
LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "local")
LLM_MODEL = os.environ.get("LLM_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
LLM_MAX_NEW_TOKENS = int(os.environ.get("LLM_MAX_NEW_TOKENS", "220"))

# --- serving (Sprint 6) ---
# Semantic cache: a query counts as a repeat when cosine similarity >= threshold.
SEMANTIC_CACHE_ENABLED = os.environ.get("SEMANTIC_CACHE", "1") == "1"
SEMANTIC_CACHE_THRESHOLD = float(os.environ.get("SEMANTIC_CACHE_THRESHOLD", "0.97"))
SEMANTIC_CACHE_MAX = int(os.environ.get("SEMANTIC_CACHE_MAX", "500"))
SEMANTIC_CACHE_TTL = int(os.environ.get("SEMANTIC_CACHE_TTL", "3600"))  # seconds
# Rate limit: requests per window, per client.
RATE_LIMIT_REQUESTS = int(os.environ.get("RATE_LIMIT_REQUESTS", "30"))
RATE_LIMIT_WINDOW_S = int(os.environ.get("RATE_LIMIT_WINDOW_S", "60"))
# Auth: when on, /api/ask needs "Authorization: Bearer <api-key>" and retrieval is
# restricted to the companies that user is entitled to see.
REQUIRE_AUTH = os.environ.get("REQUIRE_AUTH", "1") == "1"
# Conversation: how many previous turns are used to resolve a follow-up question.
CONVERSATION_WINDOW = int(os.environ.get("CONVERSATION_WINDOW", "6"))
