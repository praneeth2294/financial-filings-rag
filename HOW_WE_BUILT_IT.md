# How We Built It — the complete journey, sprint by sprint

> A narrative of building a production-grade RAG system from an empty folder to a working,
> permission-aware, multi-turn financial assistant. Written so you can follow **what** we did,
> **why**, and **what we got wrong** — the mistakes are the most useful part.

---

## The finished system in one picture

```
                            ┌───────────────────────────────────┐
                            │        YOU ASK A QUESTION         │
                            │      http://localhost:8000        │
                            └────────────────┬──────────────────┘
                                             │
  ┌──────────────────────────────────────────▼──────────────────────────────────────────┐
  │ 1. AUTH          who are you? which companies may you see?         (auth/users.py)   │
  │ 2. RATE LIMIT    30 requests / 60s per client                                        │
  │ 3. FOLLOW-UP     "What about 2022?" → "What was Apple's net income in FY2022?"       │
  │                                                       (conversation/rewrite.py)      │
  │ 4. CACHE         same question already answered? → 0.04s   (api/cache.py)            │
  │ 5. ROUTE         financial → grounded RAG │ general → labelled knowledge (router.py) │
  │ 6. GUARDRAIL     "should I buy?" → refuse, before any LLM call  (guardrails.py)      │
  └──────────────────────────────────────────┬──────────────────────────────────────────┘
                                             │  (grounded path)
  ┌──────────────────────────────────────────▼──────────────────────────────────────────┐
  │ 7. FILTERS       detect {company: AAPL, fiscal_year: 2023} + permission scope        │
  │ 8. DENSE  ─┐     BGE-small embeddings, HNSW, cosine          top-50                  │
  │    SPARSE ─┤     BM25 keyword match                          top-50                  │
  │            └──▶  RRF FUSION (server-side in Qdrant)          top-10                  │
  │ 9. RERANK        cross-encoder reads query+chunk together    top-5                   │
  └──────────────────────────────────────────┬──────────────────────────────────────────┘
                                             │
  ┌──────────────────────────────────────────▼──────────────────────────────────────────┐
  │10. GENERATE      Qwen2.5-1.5B on GPU, context fenced as untrusted DATA               │
  │11. VERIFY        does the context actually cover the company asked? else "I don't know"│
  │12. RECORD        trace + feedback + conversation turn                                │
  └──────────────────────────────────────────┬──────────────────────────────────────────┘
                                             ▼
              "$96,995 million [AAPL_10-K_FY2023, p.28]"  + sources + 👍/👎
```

And the offline half that fills the index:

```
  SEC EDGAR ──▶ fetch ──▶ HTML→PDF ──▶ parse ──▶ chunk ──▶ embed (dense+BM25) ──▶ Qdrant
                 │           │           │         │            │                    │
            idempotent   Playwright   printed-   1000 chars   BGE-small          11,212
            + registry   + images     page map   /150 overlap  + Qdrant/bm25      chunks
```

---

## Sprint 0 — Corpus and the yardstick

**Goal:** get real documents, and a way to know if we're any good.

**What we did**
1. **Chose the problem**: financial filings — because they combine text, tables and charts, the
   data is free from SEC EDGAR, and answers are *objectively checkable* (a number is right or wrong).
2. **Fetched 25 filings** (Apple, Microsoft, Alphabet, NVIDIA, Meta × FY2020–24) with a script that
   maps ticker→CIK via SEC's official file, handles paginated submission shards, and skips files it
   already has (idempotent).
3. **Converted HTML→PDF** with headless Chromium — because SEC serves HTML, but enterprise RAG is
   overwhelmingly PDF, so the PDF path is the transferable skill.
4. **Built a noisy scanned PDF** deliberately (rasterised, skewed, no text layer) so we'd have an
   OCR challenge to practise on later.
5. **Built the golden dataset** — 30 questions across 5 types (table lookup, text lookup, chart,
   multi-hop, and *unanswerable*), every answer verified **by hand** against the filing.

**What we learned**
- Fiscal years don't align: Apple ends in September, Microsoft June, NVIDIA January. Every filing
  records its own period-end date.
- Meta's older filings are named `fb-*` — the company was Facebook then. Same CIK.
- **Verification caught two wording traps** an AI-written answer key would have gotten wrong: Meta
  has no line called "total operating expenses" (it's "Total costs and expenses"), and Microsoft's
  "cash and cash equivalents" ($13,931M) is a different line from "total cash… and short-term
  investments" ($104,757M).

> **Rule established:** never write an expected answer from memory. Every number is read from the
> filing by a human. An unverified answer key grades your system against a guess.

---

## Sprint 1 — The walking skeleton

**Goal:** the smallest thing that works end to end. Ugly on purpose.

parse (PyMuPDF text) → naive 1000-char chunks → BGE-small embeddings → Qdrant → answer.

**Result:** asked *"What was Apple's net income in FY2023?"*, the correct page **was retrieved —
but ranked #3**, with all five scores crammed between 0.729 and 0.744.

**Why that mattered:** it proved the pipe worked *and* showed the exact next problem — dense search
alone can't separate the true income statement from pages that merely *sound* similar. That single
observation set the agenda for Sprints 2–4.

**Snags:** a corporate TLS proxy broke model downloads (fixed with `truststore`, which uses the
Windows certificate store), and qdrant-client had renamed `.search()` to `.query_points()`.

---

## Sprint 2 — The scoreboard

**Goal:** stop guessing. Turn "#3" into a tracked number.

- Moved from Qdrant's embedded mode to the **real Docker server** (dev/prod parity).
- Gave every chunk a **deterministic UUID** so re-ingesting overwrites instead of duplicating.
- Loaded all 25 filings: **11,212 chunks**.
- Built `eval/run.py` measuring **answer-in-context recall** — *did retrieval return a chunk from
  the right document that actually contains the gold answer?* (chosen over page-matching, which
  only worked for Apple's footer format).

**Baseline:** Recall@1 0.333 · Recall@5 0.667 · Recall@10 0.778 · **MRR 0.457**

**The valuable part — diagnosing the two misses:**

| Miss | Root cause | Fix belongs to |
|---|---|---|
| MSFT `13,931` | number exists but ranked >10 → **ranking** problem | Sprint 4 |
| META `153,168` | chunking **sliced the equity table**, splitting value from label | Sprint 3 |

Two failures, two different causes, two different sprints. That's what an eval buys you.

---

## Sprint 3 — Ingestion hardening (and a documented failure)

**Part 1 — chunking. We were wrong.**

The obvious fix for the sliced table: chunk on line boundaries (never split a row) and prepend a
context header ("Microsoft (MSFT) FY2022 — BALANCE SHEETS"). Both sound clearly correct.

| Config | MRR |
|---|---|
| naive 1000-char sliding window | **0.457** ✅ |
| structured, no prefix | 0.358 |
| structured + context prefix | 0.244 |

**Both changes made it worse.** Isolating them showed:
- the **repeated prefix diluted embeddings** — the same header on ~500 chunks pulls them together
  and makes them harder to tell apart (real contextual retrieval writes a *unique* sentence per
  chunk with an LLM; a fixed header is not the same thing)
- **line-aware chunking lost the overlap redundancy** — naive's 150-char overlap means the same
  content appears in several chunks at different offsets, so one of them frames the answer well

> **Lesson: overlap redundancy beat tidy boundaries.** Not what anyone would predict.

Chunk size swept properly: 700 → 0.162, **1000 → 0.457**, 1400 → 0.352 — an inverted U, with size
mattering *more* than any structural change.

**Part 2 — robustness (this part worked):** deterministic IDs, a **checkpoint manifest** (skip
filings whose document *and* config are unchanged), per-filing try/except with a **dead-letter**
file, and delete-then-upsert **versioning** so stale chunks never linger.

---

## Sprint 4 — Hybrid retrieval: the big win

Three changes, each measured in isolation:

| Step | R@1 | R@5 | R@10 | MRR |
|---|---|---|---|---|
| Sprint 3 baseline | 0.333 | 0.667 | 0.778 | 0.457 |
| + **Stage-2 Clean** | 0.444 | 0.444 | 0.556 | 0.457 ❌ **rejected** |
| + **metadata filters** | 0.667 | 0.778 | 0.889 | **0.716** |
| + **BM25 + RRF fusion** | 0.778 | 0.889 | **1.000** | **0.846** |
| + cross-encoder rerank | 0.667 | **1.000** | 1.000 | 0.787 |

**Metadata filtering (+57% MRR).** With 5 near-identical companies × 5 years, "Alphabet's R&D"
competes against Apple's, Meta's and NVIDIA's R&D — which look nearly identical to an embedding
model. Filtering to the right filing removes that noise *before* ranking.

**BM25 + RRF → Recall@10 = 1.000.** The two questions that had *never* been retrieved in any
configuration appeared immediately. They're exact-number lookups (`13,931`, `153,168`) — dense
search smears exact tokens; BM25 nails them. Textbook complementarity, demonstrated on our data.

**Clean was rejected** — it strips repeated **company names** ("alphabet inc."), and standard
boilerplate-removal advice assumes a *single-document* corpus. In a multi-company corpus the
repeated company name is **signal**.

**Reranking was a judgement call.** It *lowers* MRR (0.846→0.787) but is the only config reaching
**Recall@5 = 1.000** — full evidence coverage in 5 chunks instead of 10. Since the LLM sees `TOP_K`
chunks, "is the answer in those K" matters more than ranking elegance. (Reranking 25 candidates was
actively *harmful* — a mediocre reranker promotes distractors.)

---

## Sprint 5 — Generation

Self-hosted **Qwen2.5-1.5B-Instruct**. Three rules: cite every figure, say "I don't know", never
give investment advice.

| Metric | Score |
|---|---|
| Answer correctness | **1.000** (9/9) |
| Citation compliance | 0.889 → later **1.000** |
| Refusal rate | **1.000** (5/5) |

**Two things worth remembering:**

1. **Few-shot examples beat a bigger model.** With rules alone the model answered `"$96,995 million"`
   — correct but *uncited*. Adding three worked examples to the prompt fixed citations. The cheap fix
   won.
2. **Compliance must be deterministic.** Asked *"Should I buy Microsoft stock?"* the model declined —
   but with the *wrong* refusal ("not in the filings"), implying it *would* advise if the data existed.
   A legal requirement cannot depend on a 1.5B model's judgement, so advice-seeking is now refused by
   **code, before any LLM call**.

**GPU:** installing CUDA torch took generation from 191s → 9.5s (**20×**). A uv lesson: `uv run`
re-syncs to `uv.lock`, silently reverting a manual `pip install` — CUDA wheels must be declared in
`pyproject.toml`.

---

## Sprint 6 — Security and resilience

- **Prompt-injection defence.** Retrieved text is fenced as untrusted DATA and instruction-like spans
  are redacted. Tested with a poisoned chunk ordering it to become a pirate, reveal its prompt and
  claim bankruptcy — it answered correctly **and still cited**, despite the document saying "do not cite".
- **Graceful degradation.** Reranker dies → fused order; BM25 dies → dense only; store unreachable →
  clean 503. Verified by stopping Qdrant mid-flight.
- **Semantic cache.** A *reworded* repeat ("Apple FY2023 net income?") hit at 0.977 similarity in
  **0.037s vs 10.3s — ~280×**.
- **Rate limiting.** 35 rapid requests → exactly 30 × 200, 5 × 429.
- **22 unit tests — and they found a real bug.** Digit-normalisation made every figure look like
  repeated boilerplate, so `"Net income 96,995"` **would have been deleted**. Fixed with a guard:
  a line containing a formatted number is never boilerplate.

---

## Sprint 7 — Observability

- **Citation pages fixed.** First attempt assumed a constant printed↔PDF offset — measuring showed it
  **drifts** (Apple −3 early, −5 late) as unnumbered pages accumulate. The working method reads the
  number printed on each page, keeps only candidates forming an increasing sequence (rejecting stray
  table figures), and interpolates gaps. **Validated 9/9**; citation compliance reached 1.000.
- **Request tracing** — every request records each retrieved chunk with rank, page, fusion and rerank
  scores. Without it you cannot tell whether retrieval missed, the reranker buried, or the model erred.
- **Feedback flywheel** — thumbs-down exports in *golden-dataset shape*, marked `unverified` because a
  human must still confirm it.
- **CI regression gate — verified it actually fails**: healthy → exit 0; BM25 disabled →
  `recall@10=0.889 < 0.95` → exit 1.

**Checkpointing proved itself for real:** an interrupted ingest left the corpus half-updated;
re-running gave `20 skipped, 5 ingested, 40s` instead of an 8-minute rebuild.

---

## Sprint 8 — Auth, permissions and conversation

**Permission-aware retrieval.** Users have API keys (stored as SHA-256 hashes) and an entitlement to
specific companies. The restriction is applied **inside** the Qdrant query, not by filtering results
afterwards — post-filtering leaks existence and silently returns fewer results.

**The bug this exposed — the most instructive of the whole project.** A guest restricted to Apple
asked about Meta. Permissions worked perfectly: only Apple chunks were retrieved. But the model then
answered:

> *"Meta's total costs and expenses in FY2022 were **$51,345 million**"*

Fabricated. The real figure is $87,665M; **$51,345M is Apple's** operating expenses. Denied Meta's
filings, the model took a plausible number from what it *could* see and relabelled it.

> **"Answer only from the context" is not enough — the model doesn't check the context is about the
> right entity.** So we check in code: if the question names a company and no retrieved chunk is from
> that company, refuse. Now it correctly says "I don't know" (`refused: out_of_scope`).

**Conversation memory.** Follow-ups are rewritten into standalone questions **before retrieval** —
because retrieval breaks first: *"What about 2022?"* embeds to nothing useful and gives BM25 no terms.

```
Turn 1  "What was Apple's net income in FY2023?"      → $96,995M
Turn 2  "What about 2022?"
        → rewritten "What was Apple's net income in FY2022?"
        → filters {AAPL, 2022} → $99,803 ✅
```

**General questions.** A conservative router: anything financial or company-related stays on the
grounded path; clearly general questions ("what is 2+2", "who is the president") are answered from
model knowledge and **labelled** `(General knowledge — not from the filings.)`. When intent is
unclear it defaults to RAG — a general question answered by RAG is harmless ("I don't know"), but a
financial question answered *without* grounding is the dangerous error.

The semantic cache key includes the **permission scope**, or two users entitled to different data
could receive each other's answers.

---

## Final state

| | |
|---|---|
| Corpus | 25 filings · 2,959 pages · **11,212 chunks** |
| Retrieval | Recall@5 **1.000** · Recall@10 **1.000** · MRR 0.787 |
| Generation | correctness **1.000** · citations **1.000** · refusals **1.000** |
| Tests | **33 passing** |
| Code | ~3,400 lines across 40 modules |

---

## The seven lessons

1. **Build the scoreboard before the optimisations.** Two of the design's own prescriptions
   (structure-aware chunking, boilerplate removal) made things *worse*. Without the golden dataset
   we'd have shipped both and concluded RAG "doesn't work well" on financial documents.
2. **Intuition is a hypothesis, not a conclusion.** Overlap redundancy beat tidy chunk boundaries.
3. **Generic advice can be wrong for your corpus.** "Strip repeated headers" assumes one document;
   with five companies the repeated name is signal.
4. **Preview destructive operations before running them.** The cleaner was one command away from
   deleting every financial figure.
5. **Safety must be deterministic.** Advice refusal and entity-scope checks belong in code, not in a
   1.5B model's judgement.
6. **Permissions must be enforced inside the query, and the model must still be checked afterwards.**
   Correct retrieval did not prevent a fabricated cross-company answer.
7. **The cheap fix often wins.** Few-shot examples fixed citations; no larger model needed.

---

## Where to go next

| Gap | Why it matters |
|---|---|
| Backups & DR for the Qdrant volume | Rebuildable from PDFs, but slowly |
| Load testing to peak QPS | Never measured |
| Multi-hop & chart questions unscored | The harness grades table + text lookups only |
| Real per-chunk contextualization | The genuine LLM technique remains untested |
| Figures → vision, OCR path | The noisy scanned PDF is still unused |
| Postgres + Celery | JSON/SQLite files break with concurrent workers |
