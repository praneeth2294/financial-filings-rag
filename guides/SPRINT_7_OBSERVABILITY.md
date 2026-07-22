# Sprint 7 — Observability, CI Gate & Feedback Loop (DONE)

> **Goal:** make the system *inspectable* and *protected*. A production RAG you cannot debug —
> or that can silently get worse — is not production-ready, however good its scores.

---

## Final scores

| Metric | Score |
|---|---|
| Retrieval Recall@5 / @10 | **1.000 / 1.000** |
| Retrieval MRR | 0.769 |
| Answer correctness | **1.000** (9/9) |
| **Citation compliance** | **1.000** (9/9) — was 0.889 |
| Refusal rate | **1.000** (5/5) |

---

## 1. Citation page numbers fixed (the last 🟠 Medium)

**The bug:** we cited `pdf_page` whenever `printed_page` was missing — and only Apple's footer
(`"Apple Inc. | 2023 Form 10-K | 28"`) parsed. Every other filing cited a PDF index that does
**not** match the number printed on the page, so a user following the citation looked in the
wrong place.

**First attempt failed.** I assumed a constant per-document offset (printed = pdf + k). Measuring
showed the offset **drifts** — Apple runs −3 early and −5 late, because unnumbered pages
accumulate. Google was split almost 50/50 between −6 and −3.

**What works:** read the number actually printed at the bottom of each page (footers vary:
`"58"`, `"52."`, `"89"`, or Apple's labelled form), keep only candidates forming a plausible
increasing sequence — which rejects stray table figures, e.g. a TOC page yielding `"57"` — and
interpolate the gaps.

**Validated 9/9** against known statement pages across all five companies. Citation compliance
rose 0.889 → **1.000** and cited pages now match the golden pages.

> Side fix: `PARSER_VERSION` now feeds the manifest's config signature, so a parsing change
> invalidates the checkpoint and forces re-ingestion. Previously a parser change would have been
> silently skipped as "already current".

---

## 2. Request tracing (`observability/trace.py`)

Every request appends a JSONL trace: filters applied, **each retrieved chunk with its rank,
printed page, fusion score and rerank score**, the answer, cache status, injection incidents,
and per-stage timings.

Why it matters: when a user reports a bad answer, this is the only way to tell *which stage
failed* — did retrieval miss the evidence, did the reranker bury it, or did the model ignore it?

Verified live:
```
trace_id : 707c2bd7b2884ac7
filters  : {'company': 'AAPL', 'fiscal_year': 2023}
retrieved: [(1, 'AAPL_10-K_FY2023', 'p.28', 0.3656),
            (2, 'AAPL_10-K_FY2023', 'p.32', 0.3506), ...]
timings  : {'retrieval_s': 0.18, 'generation_s': 13.55, 'total_s': 13.78}
```

`GET /api/traces?limit=N` reads them back. Storage is JSONL on disk (greppable, right-sized);
in a larger deployment the same fields go to Langfuse/OpenTelemetry.

---

## 3. Feedback loop (`observability/feedback.py`)

Thumbs up/down buttons in the UI → `POST /api/feedback`, stored against the `trace_id` so a
complaint can be traced to exactly what was retrieved.

The design warned: *"thumbs-down must be REVIEWED and converted into golden cases, or you
collect data no one uses."* So `export_candidates()` writes thumbs-down items **in golden-dataset
shape**, marked `verification_status: "unverified"` — because a real answer must still be
confirmed against the filing by a human before it can grade the system.

That closes the flywheel: real failures → candidate cases → verified golden entries → the eval
that guards every future change.

---

## 4. Eval as a CI regression gate (`eval/ci_check.py`)

Runs the retrieval scoreboard and **exits non-zero** if quality falls below floors set just under
current measurements (so reranker jitter doesn't fail the build, but a real regression does).

**Verified it actually fails** — a gate that can never fail is decoration:

| Run | Result |
|---|---|
| Healthy | all PASS · **exit 0** |
| `USE_SPARSE=0` (BM25 disabled) | `recall@10=0.889 < 0.95` → **REGRESSION DETECTED · exit 1** |

```powershell
uv run python eval/ci_check.py            # gate
uv run python eval/ci_check.py --update   # record current scores as the new baseline
```

This is the direct answer to the project's two near-misses: structured chunking and the Clean
stage both *looked* like improvements and both made things worse. Now such a change fails the build.

---

## 5. Checkpointing proven under real failure

The Sprint 3 checkpoint system was tested for real this sprint: a re-ingest was interrupted
mid-run, leaving the corpus with **two different config signatures**. Re-running resumed
correctly:

```
20 skipped (already current), 5 ingested, 0 failed in 40s
```

**40 seconds instead of 8 minutes**, and no manual bookkeeping. That is checkpointing doing its
job under genuine failure conditions rather than a simulated test.

---

## Honest remaining gaps

| Gap | Note |
|---|---|
| Citations may point to an MD&A mention rather than the primary statement | The figure genuinely appears on the cited page, but it isn't always the income statement. Ranking citations by element type would fix it. |
| Auth / per-user access control | Not built. **When added, the permission scope must join the semantic-cache key**, or one user could be served another's authorised answer. |
| Backups & DR for the Qdrant volume | Not built (rebuildable from source PDFs, but slowly) |
| Load testing to peak QPS | Never run |
| Multi-hop & chart questions | Still unscored by the harness |
| Contextualize · figures→vision · OCR path | Deferred; the noisy scanned PDF is still unused |

---

## Commands

```powershell
uv run python eval/ci_check.py                 # regression gate (exit 1 on regression)
uv run python eval/ci_check.py --update        # set a new baseline
curl "http://localhost:8000/api/traces?limit=5"
curl http://localhost:8000/api/stats           # cache + feedback stats
uv run python -c "import sys; sys.path.insert(0,'.'); from observability import feedback; print(feedback.export_candidates())"
```
