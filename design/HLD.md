# High-Level Design (HLD) — Financial Filings RAG

> System-level view: what the system does, the major components, how data flows, the
> technology choices and their reasons, and how it scales. For module- and function-level
> detail see [`LLD.md`](LLD.md).

---

## 1. Problem statement

Analysts need answers from SEC 10-K filings — dense documents mixing narrative, financial
tables and charts — **fast, with a citation, and without hallucination**. A wrong financial
figure stated confidently is worse than no answer.

**Goals**
- Answer natural-language questions grounded in the filings, each with a page citation
- Refuse when the answer isn't in the documents, or when asked for investment advice
- Enforce per-user document access
- Be measurable: every quality claim backed by a number

**Non-goals (current scope)**
- Web-scale corpus (this is 25 filings / ~11k chunks)
- Multi-region / high-availability deployment
- Real-time filing ingestion

---

## 2. High-level architecture

```
                         ┌─────────────────────────────────────────────┐
                         │                 CLIENTS                     │
                         │   Web UI  ·  JSON API  ·  CLI                │
                         └───────────────────┬─────────────────────────┘
                                             │ HTTP
┌────────────────────────────────────────────▼──────────────────────────────────────────┐
│                              APPLICATION (FastAPI)                                       │
│                                                                                         │
│   ┌── Request middleware ──┐   ┌── Query pipeline ──┐   ┌── Cross-cutting ──┐           │
│   │ auth · rate limit      │   │ route · rewrite    │   │ trace · feedback  │           │
│   │ semantic cache         │   │ guardrails         │   │ metrics · logging │           │
│   └────────────────────────┘   │ retrieve · rerank  │   └───────────────────┘           │
│                                 │ generate · verify  │                                   │
│                                 └────────────────────┘                                   │
└───────┬───────────────────────┬────────────────────┬───────────────────┬───────────────┘
        │                       │                    │                   │
   ┌────▼────┐          ┌───────▼──────┐      ┌──────▼──────┐     ┌──────▼──────┐
   │ QDRANT  │          │  MODELS      │      │  APP STATE  │     │  ARTIFACTS  │
   │ dense + │          │  embed·BM25  │      │  users      │     │  traces     │
   │ sparse  │          │  rerank·LLM  │      │  sessions   │     │  feedback   │
   │ (Docker)│          │ (self-hosted │      │  registry   │     │  golden set │
   │         │          │   on GPU)    │      │  (JSON/     │     │  (files)    │
   └────▲────┘          └──────────────┘      │   SQLite)   │     └─────────────┘
        │                                     └─────────────┘
        │ writes
┌───────┴─────────────────────────────────────────────────────────────────────────────────┐
│                         OFFLINE INGESTION (batch, run on demand)                          │
│  EDGAR ─▶ fetch ─▶ HTML→PDF ─▶ parse ─▶ chunk ─▶ embed(dense+BM25) ─▶ upsert to Qdrant     │
│           idempotent · checkpointed · dead-letter · document-versioned                    │
└───────────────────────────────────────────────────────────────────────────────────────────┘
```

**Two independent loops that meet at Qdrant:** the **offline** loop fills the index; the
**online** loop answers questions. They share nothing but the vector store, so ingestion never
blocks queries.

---

## 3. Major components

| Component | Responsibility | Technology |
|---|---|---|
| **Ingestion pipeline** | Fetch filings, render to PDF, parse, chunk, embed, index | Python, Playwright, PyMuPDF, fastembed |
| **Vector store** | Store dense + sparse vectors; filtered ANN search; RRF fusion | Qdrant (Docker) |
| **Embedding models** | Dense (meaning) + sparse (keyword) vectors | BGE-small, Qdrant/bm25 — self-hosted |
| **Reranker** | Re-score the shortlist jointly (query + chunk) | BGE cross-encoder — self-hosted |
| **Generator** | Write the grounded, cited answer | Qwen2.5-1.5B — self-hosted (swappable to API) |
| **Application/API** | Orchestrate the query pipeline; serve UI + JSON | FastAPI |
| **Auth** | Identify users; resolve document entitlements | API keys (SHA-256), file-backed |
| **Conversation** | Session history; follow-up rewriting | SQLite |
| **Observability** | Traces, feedback, aggregate metrics | JSONL / files |
| **Evaluation** | Golden dataset; retrieval + generation scoreboards; CI gate | Python |

---

## 4. Request flow (online)

A question passes through cheap, high-value filters first, then the retrieval → generation core:

```
1  AUTH + RATE LIMIT      reject early; resolve permission scope
2  ROUTE                  financial → RAG · general → knowledge · date → clock · meta → history
3  FOLLOW-UP REWRITE      only for RAG-bound follow-ups, using session history
4  SEMANTIC CACHE         cache key = f(query_vector, corpus_version, permission_scope)
5  GUARDRAIL              advice-seeking refused deterministically, before any model call
6  RETRIEVE               metadata filter + permission filter → dense∥BM25 → RRF → top-10
7  RERANK                 cross-encoder → top-5
8  RELEVANCE GUARD        context actually about the company asked? else "I don't know"
9  GENERATE               grounded prompt, context fenced as untrusted DATA → cited answer
10 RECORD                 trace + token usage + conversation turn; cache the result
```

**Design principle — cheapest, safest checks first.** Auth, rate limit, cache, guardrail and
routing all short-circuit before any GPU work, so refusals and cache hits cost ~0.

---

## 5. Key design decisions

| Decision | Choice | Rationale |
|---|---|---|
| Retrieval strategy | **Hybrid** dense + BM25, RRF fusion | Dense matches meaning, BM25 matches exact figures; measured +0.39 MRR together |
| Fusion location | **Server-side in Qdrant** | One round trip; no client-side score normalisation |
| Reranking | Cross-encoder on a **10-candidate** shortlist | Reaches Recall@5 = 1.0; larger shortlists promoted distractors (measured) |
| Model hosting | **Self-hosted by default**, API adapter available | Data residency for regulated corpora; measured quality is sufficient |
| Access control | Filter **inside** the vector query | Post-filtering leaks document existence and undercounts results |
| Compliance | **Deterministic** advice refusal + entity guard | Legal behaviour must not depend on a model's judgement |
| Change control | **Golden dataset + CI gate** | Two "best-practice" ideas measurably hurt; the gate blocks regressions |
| State store | **JSON/SQLite** now, Postgres designed | Adequate single-process; documented migration path |

---

## 6. Data flow — one number's journey

```
Apple 10-K PDF ─parse→ "Net income ... 96,995" ─chunk→ chunk#N (+company=AAPL, fy=2023, page=28)
   ─embed→ dense vector + BM25 sparse vector ─upsert→ Qdrant point

"What was Apple's net income in FY2023?"
   ─route→ RAG ─filter→ {company:AAPL, fy:2023} ─dense∥BM25→ RRF → rerank → chunk#N at top
   ─generate→ "$96,995 million [AAPL_10-K_FY2023, p.28]"
```

---

## 7. Scaling model

| Dimension | Current | To scale |
|---|---|---|
| Query throughput | Single FastAPI process | Stateless → add replicas behind a load balancer; move cache + rate limit to Redis |
| Vector search | One Qdrant node | Qdrant cluster; HNSW graph is RAM-bound, so size by vectors × dims |
| Generation | One GPU, serial | Batch/queue; or route to a hosted LLM for burst |
| Ingestion | Synchronous script | Celery + Redis workers; the pipeline is already idempotent + checkpointed |
| App state | JSON/SQLite | Postgres (users, sessions, feedback, registry) |
| Objects | Local filesystem | S3/MinIO for PDFs + images |

**Predicted first bottleneck under load:** the vector store's RAM (HNSW graph) or the GPU
serialising generation — not the application layer, which is stateless.

---

## 8. Reliability & security

- **Graceful degradation:** reranker down → fused order; BM25 down → dense-only; vector store
  unreachable → clean `503`. A degraded answer beats an error.
- **Idempotent, resumable ingestion:** deterministic point IDs; a manifest lets an interrupted
  run resume; failures go to a dead-letter file.
- **Prompt-injection defence:** retrieved text is fenced as untrusted data; instruction-like
  spans are redacted.
- **Permission-aware retrieval:** entitlements enforced inside the query; scope is part of the
  cache key so users can't be served each other's answers.
- **Rate limiting:** per-client sliding window.

---

## 9. Non-functional characteristics (measured, single machine)

| Property | Value | Note |
|---|---|---|
| Retrieval quality | Recall@5 = 1.000, MRR 0.787 | on the golden set |
| Generation quality | correctness 1.000, citations 1.000, refusals 1.000 | on the golden set |
| Latency (total) | p50 4.2 s, p95 13 s | dev traffic; retrieval p50 0.23 s |
| Tokens per answer | ~1,900 (prompt-dominated ~66:1) | context is the cost lever |
| **Not measured** | throughput / concurrency | requires a deployment — see [`ROADMAP.md`](../ROADMAP.md) |
