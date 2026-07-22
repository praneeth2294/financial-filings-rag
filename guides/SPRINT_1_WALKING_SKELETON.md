# Sprint 1 — Walking Skeleton (DONE)

> **Goal:** the smallest end-to-end RAG that works: a question goes in, a grounded,
> cited answer comes out. Ugly on purpose — every later sprint improves a *measured* result.

## What we built

```
 parse (PyMuPDF text)  ->  naive chunks  ->  BGE-small embeddings  ->  Qdrant (dense, cosine)
        |                       |                    |                        |
   ingestion/parse       ingestion/chunk      ingestion/embed          ingestion/index
                                                                             |
 question  ->  BGE embed query  ->  Qdrant dense search (top-5)  ->  grounded answer + citations
                    |                        |                              |
              retrieval/search        ingestion/index               generation/answer
```

Entry points:
- `uv run python scripts/ingest_one.py AAPL_10-K_FY2023` — ingest one filing
- `uv run python scripts/ask.py "What was Apple's net income in FY2023?"` — ask

## Deliberate scope (skeleton, not production)

| Piece | Sprint 1 | Upgraded in |
|---|---|---|
| Parsing | PyMuPDF plain text | Sprint 3 (Docling: tables, figures→vision, OCR) |
| Chunking | fixed-size sliding window (1000 chars, 150 overlap) | Sprint 3 (structure-aware, tables whole) |
| Embeddings | BGE-small on CPU | tune / GPU later |
| Vector store | Qdrant **embedded local mode** | Docker server (compose file ready) — just needs Docker Desktop running + `QDRANT_URL` |
| Retrieval | dense only, top-5 | Sprint 4 (BM25 + RRF + rerank) |
| Generation | extractive (top chunk) + grounded prompt | Sprint 5 (self-hosted LLM, "I don't know", citations) |

## The result — proof the pipe works, and what to fix next

Query: *"What was Apple's net income in FY2023?"* (golden q009, answer $96,995M, printed p.28)

```
Rank 1: p.47  0.744  segment operating income   (plausible, wrong)
Rank 2: p.40  0.737  tax reconciliation
Rank 3: p.28  0.734  ★ income statement: "Net income $ 96,995"   <- golden source
Rank 4: p.28  0.733  ★ income statement header
Rank 5: p.32  0.729  cash flow statement
```

**Takeaways (these motivate the roadmap):**
- ✅ The correct page is retrieved — **Recall@5 = hit**. The pipe works end to end.
- ⚠️ It ranks **#3, not #1**, and all scores are crammed in 0.729–0.744. Dense-only search can't
  separate the true income statement from pages that merely *sound* similar.
- → **Sprint 4** fixes ranking: **BM25** rewards the exact phrase "net income"; a **cross-encoder
  reranker** reads query+chunk together and lifts the real answer to #1.
- → **Sprint 2** (next) turns "#3" into a *number* by running this against the whole golden set
  (Recall@K, MRR), so every later change is measured, not guessed.

## Setup notes worth remembering

- **SSL / corporate proxy:** this machine is behind a TLS-inspection proxy whose root CA is in
  the Windows store, so `huggingface_hub` (httpx) downloads failed cert verification. Fixed with
  **`truststore`** (uses the OS trust store), injected in `config.py` before any HTTPS call.
- **Qdrant API:** use `query_points(...)` (the old `.search()` was removed in client ≥1.12).
- **Docker Desktop** wasn't running, so we used Qdrant local mode. To use the server:
  `docker compose up -d` then `set QDRANT_URL=http://localhost:6333`.

## Next: Sprint 2 — evaluation harness
Wire `data/golden/golden.jsonl` into Recall@K + MRR (retrieval) and faithfulness (generation),
run as a repeatable script. From then on, RAG is engineering, not vibes.
