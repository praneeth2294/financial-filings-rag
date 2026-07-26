# Financial Filings RAG

A production-grade Retrieval-Augmented Generation system over **25 SEC 10-K filings**
(Apple, Microsoft, Alphabet, NVIDIA, Meta · FY2020–2024). Ask a question in plain English,
get an answer grounded in the filings **with a page citation** — or an honest refusal.

Built from scratch: no LangChain, no LlamaIndex. Self-hosted models by default, so no
document text leaves the machine.

```
Q: What was Apple's net income in FY2023?
A: $96,995 million [AAPL_10-K_FY2023, p.28].

Q: Should I buy Microsoft stock?
A: I cannot provide investment advice. I can only report figures and statements
   found in the filings.                                    (refused in 0.0s, no LLM call)
```

## Measured results

Scored against a **hand-verified golden dataset** — every expected answer read from the
filing by a human, never generated.

| Retrieval | | Generation | |
|---|---|---|---|
| Recall@5 | **1.000** | Answer correctness | **1.000** (9/9) |
| Recall@10 | **1.000** | Citation compliance | **1.000** (9/9) |
| MRR | 0.787 | Refusal rate (must-not-answer) | **1.000** (5/5) |

Reproduce: `uv run python eval/run.py` and `uv run python eval/run_generation.py`.

## What makes this different

Most RAG portfolios show a pipeline that works. This one shows **what was measured, and what
failed measurement**:

| Idea | Measured effect | Kept? |
|---|---|---|
| Hybrid retrieval (BM25 + RRF) | Recall@10 0.778 → **1.000** | ✅ |
| Metadata filtering (company/year) | MRR 0.457 → **0.716** | ✅ |
| Cross-encoder reranking | MRR ↓, but Recall@5 → **1.000** | ✅ (judgement call) |
| Structure-aware chunking | MRR 0.457 → **0.358** | ❌ rejected |
| Boilerplate removal ("Clean" stage) | MRR 0.716 → **0.509** | ❌ rejected |
| Chunk size 700 / 1400 vs 1000 | 0.162 / 0.352 vs **0.457** | ❌ rejected |

Two of these were textbook "best practices" that made things **worse** on this corpus. Without
the evaluation harness they'd have shipped as improvements.

> Full story: [`HOW_WE_BUILT_IT.md`](HOW_WE_BUILT_IT.md)

## Architecture

```
                          ┌──────────── ASK ────────────┐
                          │   http://localhost:8000     │
                          └──────────────┬──────────────┘
  1 AUTH          who are you? which companies may you see?
  2 RATE LIMIT    30 req / 60 s per client
  3 FOLLOW-UP     "What about 2022?" → "What was Apple's net income in FY2022?"
  4 CACHE         semantically-similar repeat → 0.04 s
  5 ROUTE         financial → RAG │ general → labelled │ date → server clock
  6 GUARDRAIL     "should I buy?" → refused before any LLM call
                          ┌──────────────┴──────────────┐
  7 FILTERS       {company: AAPL, fiscal_year: 2023} + permission scope
  8 DENSE  ─┐     BGE-small · HNSW · cosine            top-50
    SPARSE ─┤     BM25                                 top-50
             └──▶ RRF FUSION (server-side in Qdrant)   top-10
  9 RERANK        cross-encoder reads query+chunk jointly  top-5
                          ┌──────────────┴──────────────┐
 10 GENERATE      context fenced as untrusted DATA
 11 VERIFY        context actually about the company asked? else "I don't know"
 12 RECORD        trace · feedback · conversation turn
                          └─────────────────────────────┘
```

Offline pipeline that fills the index:

```
SEC EDGAR → fetch → HTML→PDF → parse → chunk → embed (dense + BM25) → Qdrant
             │        │          │        │         │                    │
        idempotent  Playwright  printed  1000 ch  BGE-small +        11,212
        + registry  + images    page map /150 ov  Qdrant/bm25         chunks
```

## Stack

| Layer | Choice | Why |
|---|---|---|
| Vector DB | **Qdrant** (Docker) | dense + sparse vectors and RRF fusion in one engine |
| Embeddings | **BGE-small** (self-hosted) | 384-dim, runs on GPU, no data leaves the box |
| Keyword | **BM25** via fastembed | exact figures dense search smears |
| Reranker | **BGE cross-encoder** | reads query + chunk jointly |
| LLM | **Qwen2.5-1.5B-Instruct** (self-hosted) | swappable — see below |
| API | **FastAPI** | web UI + JSON API |
| Deps | **uv** | pinned, reproducible, CUDA wheel included |

### Swappable LLM backend

Self-hosted by default; an OpenAI-compatible backend is included behind the same interface:

```bash
LLM_PROVIDER=local     # default — self-hosted, nothing leaves the machine
LLM_PROVIDER=openai    # any OpenAI-compatible endpoint (set OPENAI_API_KEY,
                       # and LLM_BASE_URL for Azure / Together / vLLM / Ollama)
```

> The `local` path produced every number in this README. The `openai` path is verified
> against a mock implementing the Chat Completions contract (request shape, auth, parsing,
> error handling) but has **not** been run against the paid API.

## Production features

- **Permission-aware retrieval** — entitlements applied *inside* the Qdrant query, not by
  filtering results afterwards (post-filtering leaks existence)
- **Prompt-injection defence** — retrieved text fenced as untrusted data; instruction-like
  spans redacted. Tested against a poisoned document
- **Deterministic compliance** — investment-advice refusal runs in code, before the LLM
- **Context-relevance guard** — refuses if the retrieved context isn't about the company asked
  (caught a real cross-tenant hallucination)
- **Idempotent, checkpointed ingestion** — an interrupted run resumes; a bad filing goes to a
  dead-letter file instead of killing the run
- **Graceful degradation** — reranker down → fused order; BM25 down → dense; store down → 503
- **Semantic cache** — reworded repeats served in 0.04 s (~280× faster)
- **Tracing + feedback loop** — thumbs-down exports as candidate golden cases
- **Token accounting + latency percentiles** — `GET /api/metrics` computes p50/p95/p99 and
  tokens-per-answer from the request traces (no external tracing service required)
- **CI regression gate** — `eval/ci_check.py` exits non-zero if retrieval quality drops
- **58 unit tests**

## Quick start

Requires **Docker Desktop**, **Python 3.12**, and [**uv**](https://docs.astral.sh/uv/).
A CUDA GPU is optional (CPU works, ~20× slower).

```bash
uv sync                                  # install (incl. pinned CUDA torch)
uv run playwright install chromium       # for HTML→PDF rendering
docker compose up -d                     # start Qdrant

# build the corpus (~20 min, one time)
uv run python ingestion/fetch/fetch_edgar.py
uv run python ingestion/fetch/html_to_pdf.py
uv run python scripts/ingest_all.py --reset

# run it
uv run uvicorn api.main:app --port 8000
```

Open **http://localhost:8000**. Demo users: `demo-admin-key` (all companies),
`demo-tech-key` (Apple + Microsoft), `demo-guest-key` (Apple only) — switch in the UI to see
permissions change the answers.

Full command reference: [`RUNBOOK.md`](RUNBOOK.md)

## Try these

| Ask | What happens |
|---|---|
| *What was Apple's net income in FY2023?* | grounded answer + page citation |
| *What about 2022?* | follow-up rewritten using conversation history |
| *Should I buy Microsoft stock?* | refused in 0.0 s, before the LLM |
| *What is today's date?* | answered from the server clock, not the filings |
| As **Guest**, ask about Meta | *"I don't know"* — permissions block it |

## Documentation

| Doc | Contents |
|---|---|
| [`design/HLD.md`](design/HLD.md) | High-level design — components, data flow, scaling |
| [`design/LLD.md`](design/LLD.md) | Low-level design — modules, schemas, algorithms, API |
| [`HOW_WE_BUILT_IT.md`](HOW_WE_BUILT_IT.md) | The full sprint-by-sprint journey, with the failures |
| [`RUNBOOK.md`](RUNBOOK.md) | Every command, by sprint |
| [`RAG_CONCEPTS_EXPLAINED.md`](RAG_CONCEPTS_EXPLAINED.md) | Every term explained plainly |
| [`BUILD_ARCHITECTURE.md`](BUILD_ARCHITECTURE.md) | Architecture and locked decisions |
| [`CODE_REVIEW.md`](CODE_REVIEW.md) | Code vs design, with open issues |
| [`PRODUCTION_READINESS_AUDIT.md`](PRODUCTION_READINESS_AUDIT.md) | Plan vs reality gap analysis |
| [`ROADMAP.md`](ROADMAP.md) | What's done, and what's deliberately not — with reasons |

## Scope and limitations

Stated plainly, because overstating is worse than a small scope:

- **Corpus is 11,212 chunks** from 25 filings — a realistic test, not web scale
- **Not load-tested.** Latency percentiles from development traffic are available via
  `/api/metrics`, but concurrency has never been measured. See [`ROADMAP.md`](ROADMAP.md)
- **Runs on one machine.** Async workers (Celery/Redis) are designed but not built; state lives
  in JSON/SQLite rather than Postgres
- **1.5B generation model.** Perfect on the grounded path; weaker on ungrounded general
  knowledge, where it can still be wrong
- **Not deployed** — local only
- **Deferred:** table/figure extraction via vision, OCR for scanned PDFs, per-chunk LLM
  contextualization

## Licence

MIT — see [`LICENSE`](LICENSE).
