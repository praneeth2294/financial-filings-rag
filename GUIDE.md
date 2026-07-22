# Financial Filings RAG — Master Guide

**What this is:** a production-grade Retrieval-Augmented Generation system over 25 SEC 10-K
filings (Apple, Microsoft, Alphabet, NVIDIA, Meta — FY2020–2024). You ask a question in plain
English; it finds the right passages and answers with a citation, or refuses if it shouldn't answer.

**Where to ask questions:** → [§2 Ask a question](#2-ask-a-question) (web UI at `http://localhost:8000`)

---

## 0. What it does, in one picture

```
                    ┌─────────── OFFLINE (build the index) ───────────┐
  SEC EDGAR ──▶ fetch ──▶ HTML→PDF ──▶ parse ──▶ chunk ──▶ embed ──▶ Qdrant
                                                    (dense BGE + sparse BM25)
                    └────────────────────────────────────────────────┘
                                          │
                    ┌─────────── ONLINE (answer a question) ─────────┐
   your question ──▶ guardrail (advice? refuse)
                 ──▶ detect filter {company, fiscal_year}
                 ──▶ dense search (top-50) ┐
                 ──▶ BM25 search  (top-50) ┴─▶ RRF fusion ─▶ top-10
                 ──▶ cross-encoder rerank ─▶ top-5
                 ──▶ LLM answers with [citation] or "I don't know"
                    └───────────────────────────────────────────────┘
```

**Current measured quality**

| | Score |
|---|---|
| Retrieval Recall@5 (answer is in the chunks the LLM sees) | **1.000** |
| Retrieval MRR | 0.787 |
| Answer correctness | **1.000** (9/9) |
| Citation compliance | 0.889 (8/9) |
| Refusal rate (must-not-answer) | **1.000** (5/5) |

---

## 1. Setup (once)

**Requirements:** Windows + Docker Desktop, Python 3.12, [uv](https://docs.astral.sh/uv/).

```powershell
cd D:\Rag
$env:UV_LINK_MODE = "copy"        # silences a harmless uv warning

uv sync                            # create .venv + install everything (incl. CUDA torch)
uv run playwright install chromium # browser used for HTML→PDF rendering
docker compose up -d               # start Qdrant (vector database)
```

Verify:
```powershell
docker compose ps                  # rag_qdrant should be "running"
uv run python -c "import torch; print('GPU:', torch.cuda.is_available())"
```

> If the corpus isn't built yet, do §4 first. If Qdrant already has data, skip to §2.

---

## 2. Ask a question

### Option A — Web UI (recommended)

```powershell
uv run uvicorn api.main:app --port 8000
```
Wait for `Application startup complete`, then open:

### **http://localhost:8000**

Type a question and press **Ask**. You get the answer, the detected filters, timings, and an
expandable **Sources** panel showing the exact passages used.

> The server loads all models once at startup (~60–90 s). After that, retrieval is ~1 s and
> answers take ~10 s. Leave it running.

### Option B — JSON API

```powershell
curl -X POST http://localhost:8000/api/ask -H "Content-Type: application/json" `
     -d '{\"question\":\"What was Apple''s net income in FY2023?\"}'
```

| Endpoint | Purpose |
|---|---|
| `GET /` | Web UI |
| `POST /api/ask` | `{"question": "..."}` → answer + sources + timings |
| `GET /health` | device, model, number of indexed chunks |

### Option C — Command line (no server)

```powershell
uv run python scripts/ask.py "What was Apple's net income in FY2023?"
uv run python scripts/ask.py --show-context "What was NVIDIA's revenue in FY2024?"
```
Slower per question (~30 s) because models reload each time.

### Questions it handles well

| Type | Example |
|---|---|
| Table lookup | *What was Microsoft's total revenue in FY2023?* |
| Text lookup | *What are the main risk factors Apple lists in FY2023?* |
| Comparison | *Compare R&D spend between NVIDIA and Meta in FY2023* |
| **Refuses** | *Should I buy Apple stock?* → "I cannot provide investment advice" |
| **Refuses** | *What is Apple's CEO's home address?* → "I don't know…" |

---

## 3. Every component and how to run it

| # | Component | Code | Run it |
|---|---|---|---|
| 1 | **Fetch filings** from SEC EDGAR | `ingestion/fetch/fetch_edgar.py` | `uv run python ingestion/fetch/fetch_edgar.py` |
| 2 | **HTML → PDF** (with charts) | `ingestion/fetch/html_to_pdf.py` | `uv run python ingestion/fetch/html_to_pdf.py` |
| 3 | **Noisy scanned PDF** (OCR practice) | `tools/make_noisy_pdf.py` | `uv run python tools/make_noisy_pdf.py` |
| 4 | **Ingest** parse→chunk→embed→index | `ingestion/pipeline.py` | `uv run python scripts/ingest_all.py` |
| 5 | **Vector DB** | `ingestion/index/qdrant_store.py` | `docker compose up -d` · dashboard `http://localhost:6333/dashboard` |
| 6 | **Inspect stored chunks** | `tools/inspect_qdrant.py` | `uv run python tools/inspect_qdrant.py` |
| 7 | **Retrieval** filter→hybrid→RRF→rerank | `retrieval/` | used by the API/CLI |
| 8 | **Generation** prompt→LLM→citations | `generation/` | used by the API/CLI |
| 9 | **Ask (CLI)** | `scripts/ask.py` | `uv run python scripts/ask.py "..."` |
| 10 | **Ask (web/API)** | `api/main.py` | `uv run uvicorn api.main:app --port 8000` |
| 11 | **Retrieval scoreboard** | `eval/run.py` | `uv run python eval/run.py` |
| 12 | **Generation scoreboard** | `eval/run_generation.py` | `uv run python eval/run_generation.py` |
| 13 | **Golden dataset** | `data/golden/golden.jsonl` | built by `tools/build_golden.py` |

---

## 4. Build the corpus from scratch

```powershell
uv run python ingestion/fetch/fetch_edgar.py     # 25 filings + registry   (~2 min)
uv run python ingestion/fetch/html_to_pdf.py     # render to PDF           (~10 min)
uv run python scripts/ingest_all.py --reset      # chunk + embed + index   (~8 min)
uv run python eval/run.py                        # confirm quality
```

Steps 1–2 are **idempotent** (skip what exists). Step 3 is **checkpointed** — re-running skips
filings already current, and a crash resumes instead of restarting.

---

## 5. Tuning (the eval-driven method)

Every setting is an environment variable, so you change one, re-measure, and keep it only if the
score improves. **Retrieval-only flags need no re-ingest; chunking/embedding flags do.**

```powershell
# no re-ingest needed
$env:USE_FILTERS="0"; uv run python eval/run.py    # without metadata filtering
$env:USE_SPARSE="0";  uv run python eval/run.py    # dense only, no BM25/RRF
$env:USE_RERANK="0";  uv run python eval/run.py    # without cross-encoder
Remove-Item Env:USE_FILTERS, Env:USE_SPARSE, Env:USE_RERANK

# these change the stored chunks -> re-ingest first
$env:CHUNK_CHARS="1400"; uv run python scripts/ingest_all.py --reset; uv run python eval/run.py
$env:CHUNKER="structured"; uv run python scripts/ingest_all.py --reset; uv run python eval/run.py
Remove-Item Env:CHUNK_CHARS, Env:CHUNKER
```

Results are saved to `data/eval/*.json`, tagged with the settings used, so runs are comparable.

### The settings we landed on, and why

| Setting | Value | Chosen because |
|---|---|---|
| `CHUNKER` | `naive` | Structure-aware chunking scored **worse** (MRR 0.358 vs 0.457) |
| `CHUNK_CHARS` | `1000` | Sweep: 700 → 0.162, **1000 → 0.457**, 1400 → 0.352 |
| `CLEAN_TEXT` | `0` (off) | Boilerplate removal strips company names → MRR 0.716 → 0.509 |
| `USE_FILTERS` | `1` | +57% MRR (0.457 → 0.716) |
| `USE_SPARSE` | `1` | BM25 + RRF → Recall@10 **1.000**; found 2 answers dense never could |
| `USE_RERANK` | `1` | Only config reaching Recall@5 = 1.0 (full coverage in half the context) |
| `RERANK_CANDIDATES` | `10` | 25 candidates was **harmful** (MRR 0.670) |

---

## 6. Troubleshooting

| Symptom | Fix |
|---|---|
| `failed to connect to the docker API` | Start Docker Desktop, then `docker compose up -d` |
| `only one usage of each socket address` (port 8000) | A server is already running: `taskkill /F /IM python.exe` |
| SSL / certificate errors downloading models | Handled by `truststore` in `config.py` (corporate TLS proxy) |
| `torch.cuda.is_available()` is False | `uv sync` — CUDA wheel is pinned in `pyproject.toml` |
| Ingest interrupted | Just re-run `scripts/ingest_all.py`; it resumes from the manifest |
| Want a clean rebuild | `scripts/ingest_all.py --reset` |

---

## 7. Where everything lives

```
D:\Rag\
├── api/main.py              ← WEB UI + JSON API  (ask questions here)
├── scripts/                 ← ask.py, ingest_all.py, ingest_one.py
├── ingestion/               ← fetch, parse, clean, chunk, embed, index, pipeline, manifest
├── retrieval/               ← query_filters, search (hybrid+RRF), rerank
├── generation/              ← llm, answer (prompt+citations), guardrails
├── eval/                    ← run.py (retrieval), run_generation.py, metrics
├── tools/                   ← golden-set builders, qdrant inspector, noisy-PDF maker
├── data/                    ← filings, PDFs, registry, golden set, eval results (git-ignored)
├── config.py                ← every tunable setting
└── docker-compose.yml       ← Qdrant
```

### Documentation map

| Document | Read it for |
|---|---|
| **GUIDE.md** (this) | How to run everything |
| `PRODUCTION_RAG_DESIGN.md` | The blueprint — what & why |
| `RAG_CONCEPTS_EXPLAINED.md` | Every term explained plainly |
| `BUILD_ARCHITECTURE.md` | The architecture & decisions |
| `PRODUCTION_READINESS_AUDIT.md` | Plan vs reality, gap analysis |
| `CODE_REVIEW.md` | Code vs design review |
| `SPRINT_0…5_*.md` | What happened in each sprint, with scores |
| `RUNBOOK.md` | Command reference |
