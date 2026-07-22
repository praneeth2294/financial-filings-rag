# Roadmap — what's done, what's deliberately not

Kept honest so the repo doesn't imply more than it delivers. Items are grouped by **why**
they're outstanding, which matters more than a flat TODO list.

---

## Done

| Area | Status |
|---|---|
| Ingestion | idempotent · checkpointed (resumable) · dead-letter · document versioning |
| Retrieval | metadata filtering · hybrid dense + BM25 · RRF fusion · cross-encoder rerank |
| Generation | citations · "I don't know" · deterministic advice refusal · context-relevance guard |
| Security | prompt-injection screening · permission-aware retrieval enforced inside the query |
| Serving | FastAPI + web UI · semantic cache · rate limiting · graceful degradation |
| Conversation | session history · follow-up rewriting before retrieval |
| Routing | grounded / general-knowledge / server-clock / conversation modes |
| Evaluation | golden dataset · retrieval + generation harnesses · CI regression gate |
| Observability | per-request traces · feedback loop · **token accounting · latency percentiles** |
| Quality | 58 unit tests · GitHub Actions |

Current measured numbers are in [`README.md`](README.md); run `uv run python -m observability.metrics`
for latency/token percentiles from your own traffic.

---

## Blocked on deployment

These cannot be produced honestly on a laptop — the numbers would be meaningless.

| Item | What it needs | Why it matters |
|---|---|---|
| **Load testing** | a deployment target | Real p95 under concurrency. The interesting result isn't raw QPS but **what breaks first** — expected: Qdrant's HNSW graph (RAM) or the GPU serialising generation |
| **Deployment** | a host | Uptime, real traffic, operational learnings |
| **Dashboards (Langfuse / OTel)** | traffic worth aggregating | The instrumentation already exists; a dashboard changes where numbers are *displayed*, not whether they're captured. `trace.record()` is one function, so swapping the sink is small |
| **Backups / DR** | a production store | Qdrant's volume is the index; it's rebuildable from PDFs but slowly |

> Note: latency percentiles and token counts **are** already available locally via
> `/api/metrics` — measured from development traffic, not a load test. The distinction is
> stated wherever the numbers appear.

---

## Blocked on scale (single-machine choices that must change with concurrency)

| Item | Current | Why it's fine now |
|---|---|---|
| Async ingestion workers (Celery/Redis) | synchronous scripts | Ingestion is a batch job, not on the request path |
| Postgres for registry/sessions/feedback | JSON files + SQLite | Safe for one process; concurrent writers need real locking |
| Object storage (S3/MinIO) | local filesystem | Only breaks with more than one machine |
| Shared cache (Redis) | in-process semantic cache | Correct for one replica; multiple replicas need a shared cache |

---

## Deferred features

| Item | Note |
|---|---|
| Figures → vision descriptions | Charts are currently ignored; the golden set has 3 chart questions that aren't scored |
| OCR path | `data/noisy_filings/` contains a deliberately scanned PDF, unused |
| Per-chunk LLM contextualization | The real Anthropic technique was never tested — only a cheap imitation, which failed |
| Multi-hop / chart eval scoring | The harness scores table + text lookups only |
| Citation element-type ranking | Citations may point at an MD&A mention rather than the primary statement |
| Cost model | Token counts now exist; the per-query cost figure does not |

---

## Known limitations (not bugs — accepted trade-offs)

- **1.5B generation model.** Perfect on the grounded path (9/9 correct, 9/9 cited); weaker on
  ungrounded general knowledge, where it can still answer about a *nearby real* entity instead
  of declining. Mitigated by prompt hardening; a larger model or a strict general-mode
  whitelist would close it further.
- **Corpus is 25 filings.** A realistic retrieval problem, not web scale.
- **Public data.** Permission-aware retrieval is built and tested, but SEC filings are public,
  so the entitlement model is demonstrated rather than load-bearing.

---

## If picking this up again, in value order

1. **Deploy + load test** — one deployment unlocks p95 under concurrency, dashboards and DR
2. **Async workers + Postgres** — the clearest distributed-systems gap
3. **Cost model** — token counts are already recorded; multiply by a rate
4. **Vision + OCR paths** — makes the chart questions scorable and uses the noisy PDF
