# Sprint 3 — Ingestion Hardening (DONE)

> **Two goals:** (1) fix the chunking weakness the Sprint 2 eval exposed, and (2) make ingestion
> genuinely production-grade (checkpointing, fault tolerance, versioning).
>
> **Outcome:** goal 2 succeeded. Goal 1 **failed** — and that negative result, caught by the
> scoreboard, is the most valuable thing in this sprint.

---

## Part 1 — The chunking experiment (a documented failure)

### The hypothesis
Sprint 2 diagnosed q016 (Meta equity `153,168`) as a **chunking** problem: naive 1000-char
windows sliced the equity table apart, separating a number from its label. The obvious fix:

1. **Line-aware chunking** — never split a table row, so label+value stay together.
2. **Context prefix** — prepend each chunk with `"Meta Platforms, Inc. (META) FY2023 10-K —
   CONSOLIDATED BALANCE SHEETS"` so a bare row knows what it belongs to.

Both sound clearly correct. Both made things worse.

### Why we didn't use a table-detection library
We first tested PyMuPDF's `find_tables()` on MSFT's balance sheet. It **over-segmented**:
returned 20 separate "tables", each a single row, with no column headers. Not reliable enough
to build on — so we implemented line-aware chunking by hand instead.

### Results (dense-only · BGE-small · top-10 · table_lookup n=9)

| Config | R@1 | R@3 | R@5 | R@10 | **MRR** |
|---|---|---|---|---|---|
| **naive 1000** (Sprint 1 baseline) | **0.333** | 0.444 | **0.667** | **0.778** | **0.457** ✅ |
| structured 1000, no prefix | 0.222 | 0.444 | 0.556 | 0.667 | 0.358 |
| structured 1000, + context prefix | 0.111 | 0.333 | 0.444 | 0.556 | 0.244 |

**Isolating the two variables** (we added a `CONTEXT_PREFIX` toggle to test them separately):

- **The context prefix hurt badly.** Removing it recovered MRR 0.244 → 0.358. Repeating the
  *same* header across all ~500 chunks of a filing pulls their embeddings toward a common
  point, making chunks harder to tell apart. **This is not contextual retrieval** — Anthropic's
  technique generates a *unique* situating sentence per chunk with an LLM. A fixed boilerplate
  header adds noise, not signal.
- **Line-aware chunking also hurt.** Even without the prefix (0.358) it lost to naive (0.457).
  **Why:** naive slides a window with **150-char overlap**, producing *redundant coverage* — the
  same content appears in several chunks at different offsets, so there's a good chance one of
  them frames the number well. Line-aware used only a 2-line overlap, losing that redundancy.

> **Lesson: overlap redundancy beat tidy row boundaries.** Not what we predicted.

### Part 1b — The eval-driven chunk-size sweep

With the chunker settled, we swept the size (this is the experiment that answers "how do we pick
chunk size?" — by measurement, not by guessing):

| Chunk size (naive) | R@1 | R@3 | R@5 | R@10 | **MRR** |
|---|---|---|---|---|---|
| 700 | 0.000 | 0.444 | 0.444 | 0.556 | 0.162 |
| **1000** | **0.333** | 0.444 | **0.667** | **0.778** | **0.457** ✅ |
| 1400 | 0.111 | 0.667 | 0.667 | 0.667 | 0.352 |

Chunk size traces an **inverted U**: too small starves the embedding of context; too large
dilutes the signal. **1000 sits near the peak** — and notice the size choice (−0.30 MRR going to
700) mattered *more* than any structural change we tried.

### Decision
`config.py` defaults are now **`CHUNKER=naive`, `CHUNK_CHARS=1000`** — chosen by measurement.
The structured chunker is kept in the repo (`ingestion/chunk/structured.py`, selectable via
`CHUNKER=structured`) as a documented negative result.

### What this means for the two Sprint 2 misses
- **q014** (MSFT `13,931`) and **q016** (META `153,168`) are *still* not retrieved.
- Chunking was **not** the lever. The Sprint 2 diagnosis for q014 (a **ranking** problem) now
  looks right for both: the evidence exists in the corpus, dense-only search just can't rank it
  into the top-10. → **Sprint 4 (BM25 + reranking) is the real fix.**

---

## Part 2 — Production hardening (this part worked)

The design doc promised these ingestion properties. All are now implemented in
`scripts/ingest_all.py`, `ingestion/manifest.py`, and `ingestion/index/qdrant_store.py`:

| Property | How it works now |
|---|---|
| **Idempotent** | Deterministic `uuid5(doc_id:chunk_index)` point IDs — re-ingesting overwrites, never duplicates |
| **Checkpointed** | `data/ingest_manifest.json` stores each filing's **PDF hash** + a **config signature** (chunker, size, overlap, prefix, model). Saved after *every* filing, so an interrupted run **resumes**. A filing is skipped only if the document *and* the settings are unchanged. |
| **Document versioning** | `delete_by_doc()` removes a filing's old chunks **before** writing new ones — so a changed doc, or a config yielding *fewer* chunks, never leaves stale points behind |
| **Fault tolerant** | Per-filing `try/except`; failures go to a **dead-letter** file (`data/ingest_failures.json`) and the run continues instead of dying |
| **Observable** | Per-filing timing + chunk counts, and an `ok / skipped / failed` summary |
| **Reset path** | `--reset` wipes collection + manifest for a clean rebuild (used for every sweep run) |

Verified in practice — a full sweep run reported:
```
Summary: 25 ingested, 0 skipped, 0 failed in 568s (11993 new chunks)
```

### Production properties scorecard (current)

| Property | Status |
|---|---|
| Idempotent | 🟢 done |
| Checkpointing / resume | 🟢 done (this sprint) |
| Fault tolerance + dead-letter | 🟢 done (this sprint) |
| Document versioning | 🟢 done (this sprint) |
| Metadata (company/year/section/page) | 🟢 done |
| Dev/prod parity (real Qdrant server) | 🟢 done |
| Eval-driven change control | 🟢 done |
| Structured logging (JSON/levels) | 🟡 human-readable prints only |
| Figures → vision (charts to text) | 🔴 deferred — needs a vision LLM; the scored metric doesn't depend on it |
| OCR path (the noisy scanned PDF) | 🔴 deferred — corpus asset exists (`data/noisy_filings/`), not wired in |
| Async job queue (Celery/Redis) | ⚪ Sprint 6 by design |

---

## Commands

```powershell
docker compose up -d                                   # Qdrant
uv run python scripts/ingest_all.py                    # resumable ingest (skips current)
uv run python scripts/ingest_all.py --reset            # clean rebuild
uv run python eval/run.py                              # scoreboard

# reproduce the sweep
$env:CHUNK_CHARS="700";  uv run python scripts/ingest_all.py --reset; uv run python eval/run.py
$env:CHUNK_CHARS="1400"; uv run python scripts/ingest_all.py --reset; uv run python eval/run.py
$env:CHUNKER="structured"; uv run python scripts/ingest_all.py --reset; uv run python eval/run.py
Remove-Item Env:CHUNK_CHARS, Env:CHUNKER
```
Full command reference: [`RUNBOOK.md`](RUNBOOK.md).

---

## The takeaway

Sprint 3's headline isn't a better score — the score is **unchanged at MRR 0.457**, because the
best config turned out to be the one we already had. The headline is that we now **know** that,
and we know *why*:

1. Three plausible "improvements" were tested and rejected **with evidence**.
2. Chunk size was chosen by **measurement** (the inverted-U curve), not by guessing.
3. Ingestion became genuinely production-grade (checkpointed, resumable, fault-tolerant, versioned).
4. The remaining failures are now confidently attributed to **ranking**, not chunking — which
   points squarely at **Sprint 4: BM25 + RRF fusion + cross-encoder reranking**.

A negative result you can trust is worth more than a positive result you can't.
