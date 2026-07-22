# Production-Grade RAG: Financial Document Intelligence Assistant

> **Goal:** A chatbot that serves ~10,000 users (analysts, finance teams, auditors) asking
> questions across financial filings (10-Ks, quarterly reports) that contain **text, tables, and charts/images**.
>
> **This document is the blueprint.** It connects every dot — from a raw PDF landing in
> storage to a streamed answer on a user's screen — before we write a line of code.
> It follows the same flow as the SwirlAI course PDF, then adds the serving, evaluation,
> and operations layers the PDF leaves out.

---

## 0. How to read this document

The system is **three things**, and we build them in this order of importance:

```
   ┌─────────────────────┐     ┌─────────────────────┐     ┌─────────────────────┐
   │  1. OFFLINE          │     │  2. ONLINE           │     │  3. THE HARNESS      │
   │  INGESTION PIPELINE  │ ──▶ │  QUERY PIPELINE      │ ◀── │  Eval + Observability│
   │  (builds the index)  │     │  (answers questions) │     │  + Serving + Cost    │
   └─────────────────────┘     └─────────────────────┘     └─────────────────────┘
        runs on a schedule          runs per user message        makes it production-grade
```

- **Pipeline 1 (Ingestion)** = the PDF's "RAG Ingestion Pipeline", "Indexing", "Chunking",
  and the *preprocessing* half of "Contextual Retrieval".
- **Pipeline 2 (Query)** = the *retrieval* half of "Contextual Retrieval",
  "Hybrid Retrieval and Re-ranking", and "Structured Outputs".
- **The Harness** = everything the PDF does **not** cover but 10k users demand.

Read section by section. By the end you'll see how a table cell in a PDF on page 74
becomes a cited number in a streamed answer.

---

## 1. The problem, precisely

**Users:** ~10,000 internal users. Assume a realistic load: 2,000 daily active users,
~5 questions each = ~10,000 queries/day, peaking around ~5–10 queries/second.

**Corpus:** SEC filings from EDGAR (free, public, unlimited). Start with **5–10 companies ×
2–3 fiscal years** (~15–30 documents, a few thousand pages). Scale up only after the
pipeline is proven.

**Why financial filings are the ideal stress test for "text + tables + images":**
- **Tables** — balance sheets, income statements: merged cells, multi-level headers,
  footnotes that modify values. You *cannot* fixed-size-split these.
- **Charts/images** — revenue trends, segment breakdowns rendered as pictures, not text.
- **Long narrative** — MD&A, risk factors: multi-page prose with cross-references.
- **Verifiable answers** — "2023 net income" is one number in one table. This makes
  evaluation *objective*, which is the whole game in production.

**The five question types** the system must handle (this drives every design choice):

| Type | Example | Stresses |
|---|---|---|
| Text lookup | "What are the main risk factors?" | Basic semantic retrieval |
| Table lookup | "What was gross margin in FY2023?" | Table extraction + table-aware chunking |
| Chart/image | "What trend does the revenue chart show?" | Vision-model ingestion |
| Multi-hop / compare | "Compare R&D spend 2022 vs 2023" | Multi-chunk retrieval + reasoning |
| **Unanswerable** | "What is the CEO's home address?" | **"I don't know" — a hallucinated number is a fireable offense** |

---

## 2. The full architecture at a glance

```
╔══════════════════════════════ OFFLINE INGESTION (Pipeline 1) ══════════════════════════════╗
║                                                                                             ║
║  EDGAR ──▶ [Ingest] ──▶ [Clean] ──▶ [Chunk] ──▶ [Contextualize] ──▶ [Embed] ──▶ [Index]     ║
║           parse PDF     normalize   structure-    LLM adds          embed +     vector +    ║
║           text/tables/  dedup/PII   aware, tables per-chunk         batched     BM25 index  ║
║           images(OCR+   quality     kept whole    context blurb                             ║
║           vision)                                                                           ║
║                                                                                             ║
║   Every step: idempotent · checkpointed · retried · logged  (the PDF's production boxes)     ║
╚═════════════════════════════════════════════════════════════════════════════════════════════╝
                                          │
                                          ▼
                        ┌──────────────────────────────────┐
                        │   STORAGE LAYER                    │
                        │   • Vector DB (dense, HNSW)        │
                        │   • BM25 / lexical index (sparse)  │
                        │   • Metadata store (company, year, │
                        │     section, page, doc version)    │
                        │   • Object store (raw PDFs, images)│
                        └──────────────────────────────────┘
                                          │
╔══════════════════════════════ ONLINE QUERY (Pipeline 2) ═══════════════════════════════════╗
║                                          ▼                                                   ║
║  User ──▶ [API/Auth] ──▶ [Guardrails] ──▶ [Query rewrite] ──▶ [Hybrid Retrieval]            ║
║  (chat)   rate-limit,    injection       resolve follow-ups   ├─ vector search (top 50)     ║
║           stream         screen,         using chat history   └─ BM25 search   (top 50)     ║
║                          metadata filter                             │                       ║
║                          (company/year)                              ▼                       ║
║                                                          [Rank Fusion — RRF]                  ║
║                                                                      │ top 25                 ║
║                                                                      ▼                       ║
║                                                          [Rerank — cross-encoder]            ║
║                                                                      │ top 5–8                ║
║                                                                      ▼                       ║
║                                          [LLM generation] ◀── prompt: system + query +       ║
║                                          streamed, with        retrieved context             ║
║                                          citations,            (Structured Outputs +         ║
║                                          "I don't know"         "I don't know" rules)         ║
║                                                                      │                       ║
║                                                                      ▼                       ║
║                                                     Answer streamed to user + citations       ║
╚═════════════════════════════════════════════════════════════════════════════════════════════╝
        │                                                                     │
        └──────────────────── THE HARNESS (wraps everything) ─────────────────┘
          • Evaluation (golden dataset, Recall@K, faithfulness) run in CI
          • Observability (trace every request: retrieved chunks, cost, latency)
          • Semantic cache (repeated questions answered from cache)
          • Access control (users only retrieve docs they're allowed to see)
          • Cost controls (prompt caching, batching, model routing)
```

Keep this diagram open while reading sections 3–11. Each section zooms into one box.

---

## 3. Pipeline 1, Stage by stage — INGESTION

This is the PDF's "RAG Ingestion Pipeline". The PDF's stages are: **Raw → Ingest → Clean →
Chunk → Embed → Index**. We implement all of them, made financial-specific.

### 3.1 Ingest — parsing the PDF (text + tables + images)

This is where "understanding the complexity of the PDF" actually happens. A 10-K has three
content types on the same page, and each needs a different tool:

| Content | Approach | Why |
|---|---|---|
| **Body text** | Layout-aware PDF parser (e.g. PyMuPDF / Docling / LlamaParse) | Preserves reading order in multi-column pages |
| **Tables** | Table-structure extractor that outputs rows/columns as markdown or HTML | A balance sheet must keep its row/column relationships, not become a word soup |
| **Charts/images** | Render page region → **vision LLM** describes it into text | A chart is pixels; we convert it to a text description so it becomes searchable |
| **Scanned pages** | OCR (Tesseract) fallback | Older filings may be image-only |

**The key production decision here:** we don't just extract text — we produce a
**normalized document model** where every element knows its type (`paragraph`, `table`,
`figure`), its page number, and its section heading. That structure is what makes
table-aware chunking and citations possible later.

**Production requirements the PDF flags (and we honor):**
- **Idempotent** — re-ingesting the same filing (by hash) does *not* create duplicates.
- **Checkpointed** — if parsing crashes on page 200 of 300, we resume, not restart.
- **Retry + fault tolerance** — a failed page goes to a dead-letter queue, doesn't kill the run.
- **Metadata extraction** — company (ticker/CIK), fiscal year, filing type, filing date,
  section, page. This metadata is *load-bearing* for filtered retrieval.
- **Logging/monitoring** — how many docs, pages, tables, failures per run.

### 3.2 Clean

The PDF lists: quality assessment, text normalization, structural refinement, OCR
correction, **PII masking**, dedup, consistency checks. For financial filings the ones
that matter most:

- **Normalize** whitespace, fix hyphenation across line breaks, strip page headers/footers
  ("Apple Inc. | 2023 Form 10-K | 42") that would otherwise pollute chunks.
- **De-duplicate** boilerplate that repeats across filings (legal disclaimers).
- **Quality filter** — drop empty/garbled extractions.
- (PII masking matters less for public filings, but the *pattern* stays — you'd need it
  for internal docs.)

### 3.3 Chunk — the make-or-break stage for tables

This is the PDF's "Chunking Strategies". The PDF teaches 7 strategies; here's how we
**choose per content type** — because the right answer for a table is different from prose:

| Element | Chunking rule |
|---|---|
| **Narrative text** | **Structure-aware**: split on section headings first, then ~400–800 token chunks with ~15% overlap. Never split mid-sentence. |
| **Tables** | **Keep the whole table as one chunk** (or split by logical row-groups if huge). A half-table is useless. Attach the table's caption + section as context. |
| **Charts/figures** | The vision-generated description becomes its own chunk, tagged with the figure caption. |

Every chunk carries metadata: `{company, fiscal_year, section, page, element_type, source_doc_id}`.
This is what lets a query like *"Apple 2023 revenue"* filter to the right company+year
*before* searching — massively improving precision.

### 3.4 Contextualize — the technique that makes financial RAG work

This is the PDF's "Contextual Retrieval" preprocessing (the Anthropic method). **Why it's
essential here:** a table row that says `Net income ... 96,995` means nothing on its own —
which company? which year? in millions? For each chunk, we call an LLM once with
*(the whole document summary + the chunk)* and ask it to generate a short situating
sentence:

> *"This row is from Apple Inc.'s FY2023 consolidated income statement; values in $ millions."*

That sentence is **prepended to the chunk before embedding and BM25 indexing**. It
dramatically improves retrieval because now the chunk is self-describing.

- **Cost note the PDF omits:** this calls an LLM per chunk at ingest time. We control cost
  with **prompt caching** (the whole-document part of the prompt is cached across all its
  chunks — cuts cost ~90%) and by batching.

### 3.5 Embed

- Batch chunks through an embedding model (managed, e.g. OpenAI/Voyage, or self-hosted
  open model like BGE). Choice is driven by the **eval harness** (section 9), not vibes.
- Store the vector + the chunk text + metadata.

### 3.6 Index

This is the PDF's "Indexing" section (Flat / LSH / HNSW / IVF, and distance metrics).
Production choice:
- **HNSW** index for the vector store (best recall/latency tradeoff at our scale; the PDF
  lists it but doesn't say when to use it — HNSW is the default for <10M vectors).
- **Cosine similarity** (embeddings are normalized).
- Build a **parallel BM25 / lexical index** over the same contextualized chunks — this is
  the "sparse" half of hybrid search we need in Pipeline 2.

**End of Pipeline 1: the corpus is now two synchronized indexes + metadata, ready to serve.**

---

## 4. Pipeline 2, Stage by stage — QUERY (per user message)

Latency budget: aim for **first token < 1.5s, full answer < 4s**. Every stage below spends
part of that budget.

### 4.1 API, auth, streaming

- A request-handling API (FastAPI-style) authenticates the user, applies **rate limiting**
  (protects against one user/one bug hammering the LLM), and opens a **streaming** response
  so the user sees tokens as they generate.

### 4.2 Guardrails + metadata filter

- **Input validation & prompt-injection screening** — reject/neutralize attempts to
  override the system prompt.
- **Metadata extraction from the query** — detect the company and fiscal year mentioned
  ("Apple 2023") so retrieval can *filter* to those documents. This is one of the biggest
  precision wins and is finance-specific.

### 4.3 Query rewriting

- Chat is multi-turn. "What about 2022?" only makes sense given the previous question.
  We rewrite follow-ups into standalone queries using the conversation history before
  retrieving.

### 4.4 Hybrid retrieval (the PDF's core teaching)

Run **two retrievers in parallel** over the same query:
- **Dense (vector)** search → top ~50. Great for conceptual/paraphrased questions.
- **Sparse (BM25)** search → top ~50. Great for exact terms, tickers, line-item names,
  numbers.

The PDF proves *why* you need both with a Precision@K worked example: neither retriever
alone finds all relevant docs; fused, they do.

### 4.5 Rank Fusion — RRF

- Merge the two ranked lists with **Reciprocal Rank Fusion**:
  `RRF(d) = Σ 1 / (k + rank_s(d))`. The PDF gives the formula but omits **k — use k ≈ 60**
  (the standard). Output: a single merged list, top ~25.

### 4.6 Rerank

- The PDF shows "Rerank: Top N → Top K" as a black box. In production this is a
  **cross-encoder reranker** (e.g. Cohere Rerank or a BGE cross-encoder): it reads the
  query and each candidate *together* and scores true relevance far more accurately than
  the first-stage retrievers. Take the **top 5–8** chunks. This is the single biggest
  quality lever after hybrid search.

### 4.7 Generation with Structured Outputs + "I don't know"

- Assemble the context window: **system prompt + user query + reranked chunks (with their
  source metadata)**.
- The LLM answers **with inline citations** ("Net income was $96,995M [Apple 10-K 2023,
  p.31]") so users can verify — non-negotiable in finance.
- **"I don't know" behavior**: if retrieved chunks don't contain the answer, the model
  must say so rather than guess. We enforce this in the prompt and check it in eval.
- **Structured Outputs** (the PDF's last section): for downstream use (e.g. returning
  `{answer, citations[], confidence}`) we specify a schema, validate the model's output
  against it, and retry on failure.

**End of Pipeline 2: a cited, streamed, grounded answer.**

---

## 5. THE HARNESS — what makes it "production-grade" (the PDF's blind spot)

The PDF gets you a *correct architecture*. These five layers get you a system that survives
10,000 users. **This is where most of the engineering effort actually goes.**

### 5.1 Evaluation — build this SECOND, before optimizing anything

You cannot tune chunk size, embedding model, or reranker by guessing. You need a scoreboard.

- **Golden dataset**: ~100–150 question/answer pairs across the five question types
  (section 1), each tagged with the exact source page. Built by hand from your corpus.
- **Retrieval metrics**: **Recall@K** (did the right chunk make it into the retrieved set?),
  **MRR** (how high was it ranked?). The PDF *names* these but never teaches them — they're
  how you measure the retriever.
- **Generation metrics**: **faithfulness** (is the answer supported by the retrieved
  context — i.e. no hallucination?), **answer relevance**, **citation correctness**.
  Measured with an LLM-as-judge.
- **Run in CI**: every change to chunking/prompt/model re-runs the eval. A change ships
  only if the score goes up. This turns RAG from art into engineering.

### 5.2 Observability — trace every single request

- For each query, log: the rewritten query, the metadata filter applied, the chunks
  retrieved (dense + sparse), the fused order, the reranked top-K, the final prompt, the
  answer, token counts, cost, and latency per stage.
- **User feedback**: thumbs up/down on each answer. Bad answers feed back into the golden
  dataset — the flywheel that improves the system over time.

### 5.3 Serving & scale (for 10k users)

- **Semantic cache**: many of 10,000 employees ask the *same* questions ("What was the
  revenue?"). Cache answers keyed by semantic similarity of the query → 30–50% of traffic
  served instantly and free.
- **Horizontal scaling**: stateless API behind a load balancer; the vector DB and rerank
  model are the components to size for peak QPS.
- **Async ingestion**: ingestion runs as background jobs (a queue/worker system), never
  blocking user queries.
- **Load test** to your concurrency target *before* launch.

### 5.4 Access control

- At 10k users, not everyone may see every document. Retrieval must **filter by the user's
  permissions** *at query time* (add allowed-doc-IDs to the metadata filter), not just
  assume the whole index is public. (For public EDGAR data this is trivial, but the
  *pattern* must be there for internal docs.)

### 5.5 Cost model

- **Ingest cost**: contextualization LLM calls (controlled by prompt caching) + embeddings.
  One-time per document version.
- **Query cost**: embedding the query + rerank + generation, × 10k queries/day. This is
  what decides your model choices. Semantic caching and model routing (cheap model for
  easy questions, strong model for hard ones) keep it sustainable.

---

## 6. Recommended tech stack (concrete, but swappable)

Nothing here is locked — we'll confirm against your constraints (cloud vs local, budget).
This is a sensible default that a real team would ship.

| Layer | Default choice | Alternative |
|---|---|---|
| PDF parsing (text/tables) | Docling or LlamaParse | PyMuPDF + Camelot |
| Chart/image understanding | Vision LLM (Claude/GPT-4-class) | — |
| OCR fallback | Tesseract | — |
| Embedding model | Voyage / OpenAI (managed) | BGE / e5 (self-hosted) |
| Vector DB | Qdrant (self-host) or Pinecone (managed) | pgvector, Weaviate, Milvus |
| Lexical/BM25 | OpenSearch / Elasticsearch | `rank_bm25` for small scale |
| Reranker | Cohere Rerank | BGE cross-encoder (self-host) |
| Generation LLM | Claude / GPT-4-class | Open model (Llama) self-host |
| Orchestration | LangGraph or plain Python | LlamaIndex |
| Serving API | FastAPI + streaming | — |
| Ingestion jobs | Celery / Prefect / Dagster | — |
| Eval | Ragas + custom golden set | — |
| Observability | LangSmith / Langfuse | OpenTelemetry + custom |

---

## 7. The build plan — sprints (mirrors the PDF's structure)

We build in **thin end-to-end slices**, each measured against the eval harness. Never build
one stage to perfection in isolation — build the whole chain thin, then thicken it.

**Sprint 0 — Scope & data**
- Pick the companies + years. Download the 10-Ks from EDGAR.
- Draft the **question taxonomy** and a first **golden dataset** (~30 Q/A to start).

**Sprint 1 — Walking skeleton (ugly but end-to-end)**
- Parse ONE filing (text only), naive fixed-size chunks, one vector store, basic retrieve,
  basic LLM answer. No tables, no hybrid, no rerank.
- Goal: a question goes in, a grounded answer comes out. Prove the pipe.

**Sprint 2 — Evaluation harness**
- Wire up Recall@K, MRR, faithfulness against the golden set. *Now every later change is
  measured.*

**Sprint 3 — Ingestion hardening (the hard PDF part: tables + images)**
- Table extraction, chart→vision descriptions, structure-aware + table-aware chunking,
  metadata, idempotency, checkpointing.
- Measure the retrieval-metric jump on table/chart questions.

**Sprint 4 — Retrieval quality**
- Add BM25, RRF hybrid fusion, cross-encoder reranking, contextual chunks. Each change
  validated on the eval harness.

**Sprint 5 — Generation quality**
- Citations, "I don't know" behavior, structured outputs, query rewriting for multi-turn.

**Sprint 6 — Serving & scale**
- Streaming API, auth, rate limiting, semantic cache, async ingestion jobs, load test to
  peak QPS.

**Sprint 7 — Observability & feedback loop**
- Per-request tracing, dashboards, thumbs up/down feeding the golden dataset.

---

## 8. How the dots connect — one number's journey

To make it concrete, here's the life of *"What was Apple's net income in FY2023?"*:

1. **Ingest**: Apple's 2023 10-K PDF is parsed; the income-statement **table** on page 31 is
   extracted as structured rows, kept whole as one chunk.
2. **Contextualize**: an LLM prepends *"Apple Inc. FY2023 consolidated income statement,
   $ millions"* to that table chunk.
3. **Embed + Index**: the chunk is embedded (→ vector DB) and indexed lexically (→ BM25),
   tagged `{company: Apple, year: 2023, section: Financial Statements, page: 31}`.
4. **Query**: user asks the question. Guardrails detect `company=Apple, year=2023` and set a
   metadata filter.
5. **Hybrid retrieve**: vector search finds it semantically; BM25 finds it via "net income";
   both return it high.
6. **RRF**: fusion ranks it #1.
7. **Rerank**: cross-encoder confirms it's the best match; it's in the top 5.
8. **Generate**: LLM reads the table chunk, answers *"Apple's net income for FY2023 was
   \$96,995 million [Apple 10-K 2023, p.31]"* — streamed, cited.
9. **Harness**: the eval set has this exact Q/A, so we *know* the system gets it right;
   the trace shows what was retrieved; if it were wrong, the thumbs-down would flag it.

That's the whole system in one question.

---

## 9. What I need from you before we code

Only three decisions change the concrete tech choices (the architecture above is fixed):

1. **Cloud vs local** — managed services (Pinecone/OpenAI/Cohere; faster to ship) vs
   self-hosted (Qdrant/BGE/open models; more to learn, no per-call cost).
2. **Learning depth vs shipping speed** — build more from scratch (great for understanding)
   vs lean on frameworks (LangGraph/LlamaIndex; faster).
3. **Confirm the corpus** — which 5–10 companies + years to start with.

Once you tell me these, Sprint 0 begins: download the filings, draft the question taxonomy,
and build the first golden dataset — still before the real code.
