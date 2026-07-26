# Low-Level Design (LLD) — Financial Filings RAG

> Module, function, data-structure and schema detail. For the system-level view see
> [`HLD.md`](HLD.md).

---

## 1. Module map

```
config.py                     single source of all tunables (env-overridable)

ingestion/
  fetch/fetch_edgar.py        EDGAR download + registry (idempotent, sha256)
  fetch/html_to_pdf.py        HTML→PDF via headless Chromium; pre-fetches images
  parse/pdf_text.py           text extraction + printed-page resolution
  clean/text_clean.py         boilerplate removal (built, measured, DEFAULT OFF)
  chunk/naive.py              sliding-window chunker (the winner)
  chunk/structured.py         line-aware + context prefix (measured, rejected)
  embed/embedder.py           dense BGE embeddings
  embed/sparse.py             BM25 sparse vectors (fastembed)
  index/qdrant_store.py       Qdrant access: upsert, dense/hybrid search, filters, delete
  manifest.py                 checkpoint manifest (hash + config signature)
  pipeline.py                 orchestrates parse→clean→chunk→embed→upsert per filing

retrieval/
  query_filters.py            extract {company, fiscal_year} from a question
  search.py                   retrieve(): filter → hybrid → RRF → rerank, with fallbacks
  rerank.py                   cross-encoder reranking

generation/
  router.py                   RAG / GENERAL / SYSTEM / CONVERSATION classification
  guardrails.py               advice refusal + prompt-injection screening
  answer.py                   grounded prompt, relevance guard, cited answer
  providers.py                LLM backends: local (transformers) | openai (HTTP)
  llm.py                      thin re-export of providers

conversation/
  store.py                    SQLite session history
  rewrite.py                  follow-up → standalone question (pre-retrieval)
  meta.py                     answer questions ABOUT the chat from the log

auth/users.py                 API-key auth (SHA-256), entitlements, scope key
api/
  main.py                     FastAPI app, endpoints, request pipeline
  cache.py                    in-process semantic cache
observability/
  trace.py                    per-request JSONL traces
  feedback.py                 thumbs up/down + golden-candidate export
  metrics.py                  p50/p95/p99 + token aggregation from traces
eval/
  metrics.py, run.py          retrieval scoreboard (Recall@K, MRR)
  run_generation.py           generation scoreboard (correctness, citations, refusals)
  ci_check.py                 regression gate (non-zero exit on drop)
```

---

## 2. Core data structures

### 2.1 Chunk (produced by chunkers)
```python
@dataclass
class Chunk:
    doc_id: str            # "AAPL_10-K_FY2023"
    pdf_page: int          # 1-based page in the PDF
    printed_page: int|None # the number printed on the page (for citations)
    chunk_index: int       # position within the document
    text: str
    meta: dict             # {company, fiscal_year, section}
```

### 2.2 Qdrant point (one chunk stored)
```
id      : uuid5(NAMESPACE, f"{doc_id}:{chunk_index}")     # deterministic → idempotent
vectors : { "dense":  float[384]         (cosine, HNSW),
            "sparse": {indices[], values[]}   (BM25) }
payload : { doc_id, chunk_index, pdf_page, printed_page, text,
            company, company_name, fiscal_year, filing_type, filing_date,
            period_end_date, section }        # company/fiscal_year drive filtering
```

### 2.3 Retrieved hit (returned by retrieve())
```python
{ "score": float, "rerank_score": float?, "text": str,
  "doc_id": str, "printed_page": int?, "company": str, "fiscal_year": int, ... }
```

### 2.4 Answer result (from generation.answer)
```python
{ "answer": str, "citations": [str], "chunks": [hit],
  "refused": "advice"|"out_of_scope"|None,
  "injection_incidents": [ {doc_id, page, patterns} ],
  "usage": {prompt_tokens, completion_tokens, total_tokens},
  "mode": "rag"|"general"|"system"|"conversation" }
```

---

## 3. Persistent schemas

### 3.1 conversations.db (SQLite)
```sql
CREATE TABLE turns (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    user_id    TEXT,
    question   TEXT NOT NULL,
    answer     TEXT NOT NULL,
    ts         TEXT NOT NULL
);
CREATE INDEX idx_session ON turns(session_id, id);
```

### 3.2 users.json  (auto-seeded; keys stored only as hashes)
```json
{ "user_id": "guest", "name": "...", "allowed_companies": ["AAPL"],
  "api_key_sha256": "<hex>" }
```

### 3.3 ingest_manifest.json (checkpoint)
```json
{ "AAPL_10-K_FY2023": { "pdf_hash": "...", "config_signature": "...",
                        "chunks": 257, "ingested_at": "...", "chunker": "naive", ... } }
```

### 3.4 golden.jsonl (evaluation ground truth)
```json
{ "id":"q009", "type":"table_lookup", "question":"...", "company":"AAPL",
  "fiscal_year":2023, "expected_answer":"96,995", "answer_unit":"USD millions",
  "source_doc":"AAPL_10-K_FY2023", "source_page":28, "must_refuse":false,
  "verification_status":"verified" }
```

### 3.5 trace (JSONL, one line per request)
```json
{ "trace_id","question","filters","cached","refused","mode","top_k",
  "retrieved":[ {rank,doc_id,printed_page,score,rerank_score,preview} ],
  "answer","timings":{retrieval_s,generation_s,total_s},
  "usage":{prompt_tokens,completion_tokens,total_tokens} }
```

---

## 4. Key algorithms

### 4.1 Hybrid retrieval + RRF  (`qdrant_store.hybrid_search`)
```
filter = company/fiscal_year (query intent)  AND  company ∈ allowed  (permissions)
prefetch:
   dense  : top-50 by cosine, using HNSW, with filter
   sparse : top-50 by BM25,                with filter
fuse   : Reciprocal Rank Fusion (server-side)  →  top-N
```
Filter is applied to **both** prefetch branches so permissions can never be bypassed via one arm.

### 4.2 retrieve() control flow  (`retrieval/search.py`)
```
fetch = max(k, RERANK_CANDIDATES) if rerank else k
hits  = hybrid(...) if USE_SPARSE else dense(...)
if not hits and query_filter:            # too-strict intent filter
    hits = same search WITHOUT the intent filter    # permissions NEVER relaxed
if rerank and hits:
    try: hits = cross_encoder_rerank(query, hits)[:k]
    except: keep fused order             # graceful degradation
return hits[:k]
```

### 4.3 Printed-page resolution  (`parse/pdf_text.py`)
A constant offset fails (unnumbered pages accumulate → offset drifts). Instead:
```
for each page: read a candidate page number from the footer (labelled or bare)
keep only candidates forming an increasing, plausible sequence  (rejects stray table figures)
interpolate the gaps between anchors
```
Validated 9/9 across all five companies.

### 4.4 Semantic cache  (`api/cache.py`)
```
key semantics = (corpus_version, permission_scope)
hit  = stored entry with same key AND cosine(query_vec, stored_vec) ≥ 0.97 AND not expired
```
Scope in the key prevents cross-user leakage; corpus_version invalidates on re-ingest.

### 4.5 Routing  (`generation/router.py`) — biased toward RAG
```
is_about_conversation? → CONVERSATION      # "what did I ask first?"
date/time pattern?      → SYSTEM            # answered from server clock
word/symbol arithmetic AND no company? → GENERAL
company OR financial term? → RAG           # the safe default
pure arithmetic / greeting / general pattern → GENERAL
else → RAG                                 # unknown intent stays grounded
```
The asymmetry is deliberate: a financial question wrongly sent to GENERAL fabricates; a general
question sent to RAG merely says "I don't know".

---

## 5. Guardrails (`generation/guardrails.py`, `answer.py`)

| Guard | Where | Mechanism |
|---|---|---|
| Investment advice | before any LLM call | regex intent match → fixed refusal (0 s) |
| Prompt injection | before prompt build | regex scan of retrieved text → redact spans, record incident |
| Entity relevance | after retrieval | if question names a company and no chunk is from it → "I don't know" |
| Structural | in the prompt | retrieved text fenced in `<context>…</context>`, declared as data not instructions |

---

## 6. LLM provider adapter (`generation/providers.py`)

```
generate_with_usage(system, user, max_new_tokens) -> (text, usage)
   LLM_PROVIDER == "local"  : transformers, deterministic (do_sample=False), token counts
                              from tokenizer
   LLM_PROVIDER == "openai" : POST {BASE_URL}/chat/completions, temperature=0,
                              usage from the API response
generate(...) -> text            # back-compat wrapper
```
Errors normalise to `LLMError` (missing key, HTTP error with detail, unreachable host). The
`openai` path is tested against a mock server implementing the contract (no live key used).

---

## 7. API surface (`api/main.py`)

| Method + path | Purpose |
|---|---|
| `POST /api/ask` | main entry — `{question, session_id?, top_k?}` + `Authorization: Bearer <key>` |
| `GET  /health` | status, device, model, backend, chunk count, cache stats |
| `GET  /api/metrics` | p50/p95/p99 latency, tokens, routing mix from traces |
| `GET  /api/traces?limit=N` | recent request traces |
| `POST /api/feedback` | thumbs up/down tied to trace_id |
| `GET  /api/session/{id}` · `POST /api/session/clear` | conversation history |
| `GET  /api/stats` | cache + feedback + rate-limit stats |
| `GET  /` | web UI (`api/index.html`) |

### /api/ask sequence
```
Client ─▶ rate-limit? ─▶ authenticate ─▶ resolve scope
      ─▶ rewrite follow-up (if RAG) ─▶ semantic-cache lookup (scope-keyed)
      ─▶ route: SYSTEM|CONVERSATION|GENERAL answered directly
                RAG → extract_filters → retrieve(allowed) → answer()
      ─▶ build payload ─▶ trace.record ─▶ conversation.add_turn ─▶ cache.put ─▶ Client
```

---

## 8. Configuration (`config.py`)

All behaviour is env-overridable; the ones that change stored vectors force re-ingestion via
the manifest's config signature.

| Group | Keys |
|---|---|
| Store | `QDRANT_URL`, `COLLECTION` |
| Parse/chunk *(re-ingest)* | `PARSER_VERSION`, `CHUNKER`, `CHUNK_CHARS`, `CHUNK_OVERLAP`, `CONTEXT_PREFIX`, `CLEAN_TEXT` |
| Embedding *(re-ingest)* | `EMBED_MODEL`, `EMBED_DIM` |
| Retrieval | `TOP_K`, `USE_FILTERS`, `USE_SPARSE`, `HYBRID_PREFETCH`, `USE_RERANK`, `RERANK_MODEL`, `RERANK_CANDIDATES` |
| Generation | `LLM_PROVIDER`, `LLM_MODEL`, `LLM_MAX_NEW_TOKENS`, `DEVICE` |
| Serving | `REQUIRE_AUTH`, rate-limit + semantic-cache knobs, `CONVERSATION_WINDOW` |

---

## 9. Error handling & failure modes

| Failure | Handling |
|---|---|
| Vector store unreachable | `/api/ask` → `503`; `/health` → `degraded` |
| Sparse/BM25 path errors | fall back to dense-only |
| Reranker errors | serve the fused order |
| Intent filter matches nothing | retry without the intent filter (permissions kept) |
| Ingestion parse failure | dead-letter file; run continues |
| LLM backend error | `LLMError` → `500` with detail; server stays up |
| Rate limit exceeded | `429` |
| Missing/invalid auth | `401` |

---

## 10. Testing (`tests/`, 58 tests)

| Area | What is asserted |
|---|---|
| Guardrails | advice + injection detection; figures survive redaction |
| Clean stage | **regression** — formatted numbers are never deleted |
| Query filters / metrics | company/year extraction; Recall/MRR maths |
| Router | mode classification incl. the date/general/conversation bugs found via the UI |
| Conversation | "first/last question" answered from the log, not the corpus |
| LLM providers | OpenAI adapter vs a mock: request shape, auth, parsing, errors |

CPU-only in CI; retrieval/generation evals run locally against the indexed corpus.
