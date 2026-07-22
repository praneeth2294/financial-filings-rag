# Code Review — implementation vs. the production design

> Reviewed after Sprint 5. Compares the **actual code** (~2,500 lines across 30 modules) against
> `PRODUCTION_RAG_DESIGN.md` and `BUILD_ARCHITECTURE.md`.
> 🟢 done · 🟡 partial/simplified · 🔴 missing · ⚪ deliberately deferred

---

## 1. Does the code match the designed structure?

The design specified a module layout. The code follows it closely:

| Designed | Actual | |
|---|---|---|
| `ingestion/fetch/` | `fetch_edgar.py`, `html_to_pdf.py` | 🟢 |
| `ingestion/parse/` | `pdf_text.py` | 🟡 text only — no tables/figures/OCR |
| `ingestion/clean/` | `text_clean.py` | 🟡 built, **measured, disabled** |
| `ingestion/chunk/` | `naive.py`, `structured.py` | 🟢 both, naive won |
| `ingestion/contextualize/` | — | 🔴 never built |
| `ingestion/embed/` | `embedder.py` (dense), `sparse.py` (BM25) | 🟢 |
| `ingestion/index/` | `qdrant_store.py` | 🟢 |
| `retrieval/` | `query_filters.py`, `search.py`, `rerank.py` | 🟢 |
| `generation/` | `llm.py`, `answer.py`, `guardrails.py` | 🟢 |
| `eval/` | `run.py`, `run_generation.py`, `metrics.py` | 🟢 |
| `api/` | `main.py` (UI + JSON API) | 🟡 no auth/rate-limit/streaming |
| `observability/` | — | 🔴 Sprint 7 |

**Verdict:** structure matches. The two real absences are `contextualize/` and `observability/`.

---

## 2. The designed query path, step by step

| # | Designed step | Implemented? | Where |
|---|---|---|---|
| 1 | Auth + rate limit | 🔴 | — |
| 2 | Semantic cache | 🔴 | — |
| 3 | Guardrails | 🟡 advice-refusal only; **no prompt-injection screen** | `generation/guardrails.py` |
| 3b | Metadata filter extraction | 🟢 | `retrieval/query_filters.py` |
| 3c | Query rewrite (follow-ups) | 🔴 | — |
| 4 | Hybrid dense + sparse, filtered | 🟢 | `qdrant_store.hybrid_search` |
| 5 | RRF fusion | 🟢 server-side | `FusionQuery(Fusion.RRF)` |
| 6 | Cross-encoder rerank | 🟢 | `retrieval/rerank.py` |
| 7 | Context window + rules | 🟢 | `generation/answer.py` |
| 8 | LLM generation | 🟡 works; **not streamed** | `generation/llm.py` |
| 9 | Post: cache, trace, feedback | 🔴 | — |

**7 of 11 implemented.** The four gaps are all serving/observability concerns (Sprints 6–7).

---

## 3. Code quality review

### Strengths
- **Single source of configuration.** Every tunable lives in `config.py` and is env-overridable,
  which is what made the eval-driven sweeps possible without code edits.
- **Honest comments.** Rejected approaches carry their measured numbers in the code
  (`CLEAN_TEXT` documents *why* it's off), so a future reader can't silently repeat the mistake.
- **Ingestion robustness is real**, not aspirational: deterministic IDs, checkpoint manifest,
  per-filing try/except with dead-letter, delete-then-upsert versioning.
- **Safety is deterministic where it must be** — advice refusal runs in code before the LLM.
- **Failed experiments are kept, not deleted** (`chunk/structured.py`, `clean/text_clean.py`),
  toggleable for re-testing.

### Issues found

> **Update after Sprint 6:** the High-severity issue and three Mediums are now FIXED.

| Severity | Issue | Status |
|---|---|---|
| ~~🔴 High~~ | **Prompt injection from documents.** Retrieved text went straight into the prompt; a crafted PDF could hijack answers. | ✅ **FIXED** — `<context>` fencing + "data not instructions" rule + pattern redaction in `guardrails.py`. Verified against a live attack. |
| ~~🟠 Med~~ | **No failure fallbacks.** Qdrant/reranker failure raised. | ✅ **FIXED** — reranker down → fused order; sparse down → dense; empty filter → unfiltered retry; store down → clean 503. |
| ~~🟠 Med~~ | **`@app.on_event("startup")` deprecated.** | ✅ **FIXED** — uses `lifespan=`. |
| ~~🟡 Low~~ | **No tests.** | ✅ **FIXED** — 22 unit tests; they found a real Clean-stage bug (repeated `"Net income 96,995"` would have been deleted) plus two regex gaps. |
| 🟠 Med | **Citations can be wrong-ish.** We cite `pdf_page` when `printed_page` is missing (only Apple's footer parses), so the cited number ≠ the page printed in the document. | **OPEN** — build a printed↔pdf page map at parse time |
| 🟡 Low | **`tools/` one-offs.** `verify_golden.py` / `verify_golden2.py` left in place. | OPEN — merge or move to `tools/oneoff/` |
| 🟡 Low | **Registry/manifest are JSON files**, not Postgres — fine now, unsafe with concurrent workers. | OPEN — Postgres when Celery arrives |
| 🟡 Low | **`ingest_one.py` wipes the whole collection**, surprising given its name. | OPEN — rename or make additive |

---

## 4. Production properties scorecard

| Property | Status |
|---|---|
| Idempotent ingestion | 🟢 deterministic uuid5 IDs |
| Checkpointing / resume | 🟢 manifest with hash + config signature |
| Fault tolerance + dead-letter | 🟢 per-filing try/except |
| Document versioning | 🟢 delete-then-upsert |
| Metadata for filtering | 🟢 company / fiscal_year / filing_type |
| Dev/prod parity | 🟢 real Qdrant server |
| Eval-driven change control | 🟢 two scoreboards, results archived |
| Deterministic compliance refusal | 🟢 pre-LLM guardrail |
| Structured logging | 🟡 human-readable prints |
| Auth / rate limiting | 🔴 Sprint 6 |
| Semantic cache | 🔴 Sprint 6 |
| Failure fallbacks / circuit breakers | 🔴 Sprint 6 |
| Backups & DR | 🔴 Sprint 6 |
| Access control (per-user doc filtering) | 🔴 Sprint 6 |
| Async job queue (Celery/Redis) | ⚪ Sprint 6 |
| Tracing / dashboards / cost tracking | ⚪ Sprint 7 |
| Eval in CI | ⚪ Sprint 7 |
| Feedback → golden set loop | ⚪ Sprint 7 |
| Load testing | ⚪ Sprint 6 |

---

## 5. Design ideas that were tested and **rejected**

This is the part a normal code review never has, and it's the most valuable output of the project:

| Design prescription | Measured outcome | Kept? |
|---|---|---|
| Hybrid retrieval (BM25 + RRF) | Recall@10 0.778 → **1.000** | ✅ |
| Metadata filtering | MRR 0.457 → **0.716** | ✅ |
| Cross-encoder reranking | MRR ↓ but Recall@5 → **1.000** | ✅ (judgement call) |
| Structure-aware chunking | MRR 0.457 → 0.358 | ❌ rejected |
| Stage 2 "Clean" | MRR 0.716 → 0.509 | ❌ rejected |
| Chunk size 700 / 1400 | 0.162 / 0.352 vs 0.457 @1000 | ❌ rejected |

Two of the design's own prescriptions actively **hurt** this corpus. Without the golden dataset
we would have shipped both and never known.

---

## 6. Fix list — status

| # | Item | Status |
|---|---|---|
| 1 | Prompt-injection screening | ✅ done (Sprint 6) |
| 2 | Failure fallbacks | ✅ done (Sprint 6) |
| 3 | Unit tests | ✅ done — 22 tests (Sprint 6) |
| 4 | Structured logging | ✅ done (Sprint 6) |
| 5 | **Printed↔PDF page mapping** so citations point where a human would look | 🔴 **next** |
| 6 | Auth + per-user access control (permission scope must also enter the cache key) | 🔴 open |
| 7 | Backups & DR for the Qdrant volume | 🔴 open |
| 8 | Load testing to peak QPS | 🔴 open |
| 9 | Tracing / dashboards / cost tracking · eval-in-CI · feedback→golden loop | ⚪ Sprint 7 |
| 10 | Real per-chunk contextualization · figures→vision · OCR path | ⚪ deferred |
