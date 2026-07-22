# Sprint 2 — Evaluation Harness (DONE)

> **Goal:** stop guessing. Turn "the answer ranked #3" into a **tracked number**, so every
> later change (chunking, embedding model, hybrid search, reranking) is proven better or worse
> instead of argued about.

## What we built

### 1. Production parity — moved to the real Qdrant server
Sprint 1 used Qdrant's *embedded local mode*. That is a lightweight Python re-implementation,
**not** the real engine — so dev wouldn't match production. We switched to the real server:

- `docker-compose.yml` runs `qdrant/qdrant` with a persistent volume + dashboard on :6333
- `config.py` now defaults to `QDRANT_URL=http://localhost:6333`; `QDRANT_URL=local` forces
  the embedded fallback (offline use only)

This is the **dev/prod parity** principle: the thing you develop against should behave like
the thing you deploy.

### 2. Reusable ingestion pipeline with safe IDs
`ingestion/pipeline.py` — one function ingests a filing. Point IDs are **deterministic UUIDs**
from `(doc_id, chunk_index)`:
- different documents can never collide (the old per-doc `0,1,2…` scheme would have)
- re-ingesting a filing **overwrites** its own points instead of duplicating them → idempotent

`scripts/ingest_all.py` then loaded the whole corpus: **25 filings → 11,212 chunks (~7 min, CPU)**.

### 3. The scoreboard
`eval/metrics.py` + `eval/run.py`.

**Metric choice (an honest design decision):** our golden answers cite *printed* page numbers,
but only Apple's footer format parses reliably. So instead of page-matching we measure
**answer-in-context recall**: *did retrieval return a chunk **from the right document** that
actually **contains the gold answer**?* That is a stronger signal and works across all filings.

- **Recall@K** — is correct evidence in the top-K?
- **MRR** — 1 / (rank of the first correct chunk); rewards ranking it high
- Results are saved timestamped to `data/eval/eval_*.json`, tagged with the settings used, so
  runs are comparable over time.

## The baseline result (dense-only · BGE-small · 1000-char naive chunks · top-10)

**[A] Answer-in-context — table_lookup, n=9**

| Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR |
|---|---|---|---|---|
| 0.333 | 0.444 | 0.667 | 0.778 | **0.457** |

| id | company | gold answer | rank |
|---|---|---|---|
| q008 | MSFT | 211,915 | 1 |
| q009 | AAPL | 96,995 | 4 |
| q010 | GOOGL | 45,427 | 4 |
| q011 | NVDA | 60,922 | 9 |
| q012 | META | 87,665 | 2 |
| q013 | AAPL | 152,836 | 1 |
| q014 | MSFT | 13,931 | **not found** |
| q015 | GOOGL | 5.80 | 1 |
| q016 | META | 153,168 | **not found** |

**[B] Doc-level recall — text_lookup, n=7:** `doc_recall@10 = 1.0`
The correct *filing* is always retrieved. So finding the right **document** is solved; the
problem is ranking the right **chunk** inside it.

**[C] Deliberately not scored yet (and why)**
- `multi_hop` — needs multi-document / query decomposition
- `chart_image` — answers are partly visual/approximate, no clean string to match
- `unanswerable` — tests generation **refusal**, not retrieval (Sprint 5)

## The two misses — diagnosed, not just counted

The real value of the harness: we investigated *why* each miss happened, and they had
**different root causes pointing at different fixes**.

| Miss | Diagnosis | Fix belongs to |
|---|---|---|
| **q014** MSFT `13,931` | The number **is** in the corpus (3 chunks), but the chunk carrying it reads like a *cash-flow statement* and dense search ranked it below #10 → a **ranking** problem | **Sprint 4** (BM25 + reranking) |
| **q016** META `153,168` | The number exists, but naive 1000-char chunking **sliced the equity table apart**, separating the value from its label → a **chunking** problem | **Sprint 3** (structure-aware chunking) |

That is the whole thesis in miniature: the golden set converted a vague "seems okay" into two
specific, differently-caused failures with named fixes.

## Production properties status after Sprint 2

| Property | Status |
|---|---|
| Idempotent (no duplicates on re-run) | 🟢 deterministic UUID point IDs |
| Dev/prod parity | 🟢 real Qdrant server via Docker |
| Eval-driven development | 🟢 this sprint |
| Checkpointing / resume | 🔴 not yet (Sprint 3) |
| Retry + dead-letter | 🔴 not yet (Sprint 3) |
| Document versioning | 🔴 not yet (Sprint 3) |
| Structured logging | 🟡 prints only |
| Async job queue | ⚪ deferred to Sprint 6 |

## Commands

```powershell
docker compose up -d                       # start Qdrant
uv run python scripts/ingest_all.py        # load the corpus
uv run python eval/run.py                  # THE SCOREBOARD
uv run python tools/inspect_qdrant.py      # see how a chunk is stored
```

**Next:** Sprint 3 — structure-aware chunking (target: q016) plus the ingestion robustness
(checkpointing, retries, versioning) this sprint deliberately deferred.
