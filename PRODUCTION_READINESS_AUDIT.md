# Production Readiness Audit — plan vs. reality

> Checked after Sprint 3 against `PRODUCTION_RAG_DESIGN.md` and `BUILD_ARCHITECTURE.md`.
> Honest status of **every** designed component. 🟢 done · 🟡 partial · 🔴 missing · ⚪ deliberately later

---

## A. Ingestion pipeline — the 6 designed stages (BUILD_ARCHITECTURE §2.2)

| # | Stage | Designed | Built | Status |
|---|---|---|---|---|
| 1 | **Parse** | Docling document model (`paragraph\|table\|figure`), tables→markdown, figures→vision LLM, OCR fallback | PyMuPDF plain page text only | 🔴 **big gap** |
| 2 | **Clean** | strip repeated headers/footers, fix hyphenation, normalize whitespace, drop garbled, dedupe boilerplate | **nothing** | 🔴 **skipped entirely** |
| 3 | **Chunk** | prose by section heading 400–800 tok / 15% overlap; **tables whole**; figures own chunk | naive 1000-char window, 150 overlap (chosen by sweep) | 🟡 partial |
| 4 | **Contextualize** | LLM writes a *unique* situating sentence per chunk, prompt-cached | not done (our fixed-prefix attempt is **not** this, and it failed) | 🔴 missing |
| 5 | **Embed** | dense **+ sparse (BM25)** vectors in the same point | dense only | 🔴 → Sprint 4 |
| 6 | **Index** | deterministic IDs, upsert | done | 🟢 |

### ⚠️ The finding that matters most: Stage 2 (Clean) was never built
Our chunks currently contain page furniture — e.g. a retrieved chunk literally ended with
`"Apple Inc. | 2023 Form 10-K | 47"`. Every page's header/footer is embedded as if it were
content. Across ~11k chunks that is systematic noise in every vector, and it is **cheap to fix
and directly measurable** on the golden set. This is the highest-value unclaimed item we have.

---

## B. The stored point (design §3.1)

| Payload field | Designed | Ours |
|---|---|---|
| text | ✅ | 🟢 |
| page / source doc | ✅ | 🟢 (`pdf_page`, `printed_page`, `doc_id`) |
| company / fiscal_year | ✅ (for **filtering**) | 🔴 **lost** — added by the structured chunker, but we reverted to naive |
| filing_type, filing_date | ✅ | 🔴 |
| section, element_type | ✅ | 🔴 |
| doc_version | ✅ | 🔴 (we delete-then-upsert instead) |
| **sparse vector** | ✅ | 🔴 → Sprint 4 |

**Consequence:** the design's query step 4 requires *filtered* hybrid retrieval
(`company=AAPL AND fiscal_year=2023`). We cannot do that today — the fields aren't in the payload.

---

## C. Query pipeline — the 9 designed steps (design §4)

| # | Step | Status |
|---|---|---|
| 1 | Auth + rate limit | ⚪ Sprint 6 |
| 2 | Semantic cache | ⚪ Sprint 6 |
| 3 | Guardrails, metadata-filter extraction, query rewrite | 🔴 → Sprint 5 |
| 4 | **Hybrid retrieval (dense + sparse, filtered)** | 🟡 dense only → **Sprint 4** |
| 5 | **RRF fusion (k=60)** | 🔴 → **Sprint 4** |
| 6 | **Cross-encoder rerank** | 🔴 → **Sprint 4** |
| 7 | Build context window (citations, "I don't know", no-advice) | 🟡 prompt template exists, unused |
| 8 | LLM generation, streamed | 🔴 → Sprint 5 |
| 9 | Post: cache, trace, citations, feedback | 🔴 → Sprint 6/7 |

---

## D. Infrastructure (design §5)

| Component | Designed | Ours | Status |
|---|---|---|---|
| Qdrant | ✅ | Docker server, persistent volume | 🟢 |
| Postgres | registry, chat, feedback, eval runs | **JSON files** (`registry.json`, `ingest_manifest.json`) | 🟡 deliberate simplification |
| S3 / MinIO | raw PDFs + images | **local filesystem** (`data/`) | 🟡 deliberate simplification |
| Redis | queue + semantic cache | — | ⚪ Sprint 6 |
| Celery workers + scheduler | async ingestion | synchronous scripts | ⚪ Sprint 6 |
| FastAPI service | serving | — | ⚪ Sprint 6 |
| Langfuse / OTel | tracing | — | ⚪ Sprint 7 |

The JSON-file and local-FS substitutions are fine at our scale; they become real gaps only when
we run concurrent workers (needs Postgres locking) or multiple machines (needs shared object storage).

---

## E. Ingestion robustness (design §3.1 "production requirements")

| Property | Status |
|---|---|
| Idempotent | 🟢 deterministic uuid5 IDs |
| Checkpointed / resumable | 🟢 manifest (hash + config signature), saved per filing |
| Retry / dead-letter | 🟢 per-filing try/except → `data/ingest_failures.json` |
| Document versioning | 🟢 delete-then-upsert |
| Logging / monitoring | 🟡 human-readable prints, no structured logs or metrics |
| PII masking | ⚪ N/A for public filings (pattern still unbuilt) |

---

## F. The "you'll need this" list (BUILD_ARCHITECTURE §7)

| Item | Status |
|---|---|
| Re-embedding on model change | 🟢 config signature forces re-ingest |
| Golden dataset is the big under-estimate | 🟢 built, and it has already caught a regression |
| Prompt injection **from documents** | 🔴 Sprint 5 |
| Financial-advice refusal | 🟡 rule written in prompt template; untestable until an LLM exists |
| "I don't know" behaviour | 🟡 5 refusal questions in golden set, not yet scorable |
| Failure modes / fallbacks (Qdrant down, reranker timeout) | 🔴 Sprint 6 |
| Cost ceiling + alarms | 🔴 Sprint 5/6 |
| Table serialization A/B | 🔴 blocked on Stage 1 (no table extraction) |
| Backups / DR | 🔴 Sprint 6 |
| Access control hook | 🔴 Sprint 6 |
| Evaluation drift (scheduled re-runs) | 🔴 Sprint 7 |
| Load testing | 🔴 Sprint 6 |
| CI/CD + eval-in-CI | 🔴 Sprint 7 |
| Feedback → golden set loop | 🔴 Sprint 7 |
| chunk-size / top-K / RRF-k tuning | 🟡 chunk size **done**; top-K + RRF-k → Sprint 4 |

---

## G. Verdict

**On track:** the ingestion *robustness* story (idempotent, checkpointed, fault-tolerant,
versioned), dev/prod parity, and — most importantly — the **eval-driven method**, which is
already earning its keep.

**Genuinely behind plan** (not just "scheduled later"):
1. **Stage 2 Clean — never built.** Header/footer noise is in every chunk today.
2. **Chunk metadata — regressed.** `company` / `fiscal_year` are no longer written, so the
   designed *filtered* retrieval is impossible.
3. **Stage 1 Parse — no tables/figures/OCR.** Sprint 3 attempted tables and failed; figures and
   the noisy-PDF OCR path were deferred without a plan.
4. **Stage 4 Contextualize — untried.** The real LLM-based technique was never tested; we only
   tried (and disproved) a cheap imitation.

---

## H. Revised Sprint 4 scope

Sprint 4 was "hybrid + rerank". It now also absorbs the gaps above that are cheap and measurable:

**Core (as planned — the diagnosed fix for q014/q016):**
1. **BM25 sparse vectors** in Qdrant alongside dense
2. **RRF fusion** (k=60)
3. **Cross-encoder reranking** (top-25 → top-5)
4. Tune **top-K** and **RRF k** on the golden set

**Absorbed from this audit (each measured against the scoreboard):**
5. **Stage 2 Clean** — strip repeated headers/footers, normalize whitespace. Cheap, and likely
   improves every metric. *Measure before/after.*
6. **Restore chunk metadata** (`company`, `fiscal_year`, `filing_type`, `filing_date`) on the
   naive path, then add **metadata-filtered retrieval** — the design's step 4.

**Explicitly moved to Sprint 5** (they need an LLM, so they belong with generation):
7. **Stage 4 Contextualize** — real per-chunk LLM context, prompt-cached. Test it properly this time.
8. Figures → vision descriptions, and the OCR path for `data/noisy_filings/`.

**Unchanged:** Sprint 6 = serving/scale/failure-modes; Sprint 7 = observability/CI/feedback loop.
