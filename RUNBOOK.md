# RUNBOOK — every command, by sprint

All commands run from `D:\Rag` in PowerShell.
For a guided walkthrough see [`GUIDE.md`](GUIDE.md); this file is the exhaustive reference.

---

## 0. START HERE — run the system (every session)

Three steps, in order:

```powershell
# 1. Start Docker Desktop from the Start menu, wait for the whale icon to settle.
#    Then verify the engine is up:
docker version                       # you need BOTH "Client" and "Server" sections

# 2. Start the vector database
cd D:\Rag
$env:UV_LINK_MODE = "copy"           # silences a harmless uv hardlink warning
docker compose up -d                 # starts Qdrant
docker compose ps                    # rag_qdrant should say "running"

# 3. Start the question service (leave this window open)
uv run uvicorn api.main:app --port 8000
```

Wait for `Application startup complete` (~60–90 s while models load), then open:

### 👉 **http://localhost:8000** — ask questions here

**Auth is on by default.** The UI has a **user dropdown** and sends the selected key for you —
switching users changes what the answers can draw on. Direct API calls must send the key
themselves:

| Demo API key | Sees |
|---|---|
| `demo-admin-key` | all five companies |
| `demo-tech-key` | Apple + Microsoft only |
| `demo-guest-key` | Apple only |

```powershell
curl -X POST http://localhost:8000/api/ask `
  -H "Content-Type: application/json" -H "Authorization: Bearer demo-admin-key" `
  -d '{\"question\":\"What was Apple net income in FY2023?\"}'
```

To disable auth while experimenting: `$env:REQUIRE_AUTH="0"` before starting the server.

**Shut down:**
```powershell
# Ctrl+C in the uvicorn window, then:
docker compose down                  # stop Qdrant (data is kept)
```

**Health check anytime:**
```powershell
curl http://localhost:6333/collections/filings    # vector DB: point count
curl http://localhost:8000/health                 # service: device, model, chunks
```

Verify the environment:
```powershell
uv run python -c "import torch; print('GPU:', torch.cuda.is_available())"
curl http://localhost:6333/collections/filings          # point count
uv run python tools/inspect_qdrant.py                   # config + sample stored chunks
```

Qdrant dashboard: **http://localhost:6333/dashboard**

---

## 1. Sprint 0 — build the corpus (only needed once)

```powershell
uv run python ingestion/fetch/fetch_edgar.py   # 25 filings from SEC EDGAR + registry  (~2 min)
uv run python ingestion/fetch/html_to_pdf.py   # render each to PDF, charts included   (~10 min)
uv run python tools/make_noisy_pdf.py          # synthesize a scanned/noisy PDF for OCR practice
uv run python tools/build_golden.py            # rebuild data/golden/golden.jsonl (30 questions)
```
All are **idempotent** — re-running skips work already done.

Golden-set helpers (locate/render the source pages used for hand verification):
```powershell
uv run python tools/verify_golden.py           # renders statement pages for table questions
uv run python tools/verify_golden2.py          # charts + text-section pages
```

---

## 2. Sprints 1–2 — ingest and score retrieval

```powershell
uv run python scripts/ingest_all.py            # RESUMABLE: skips filings already current
uv run python scripts/ingest_all.py --reset    # wipe collection + manifest, full rebuild
uv run python scripts/ingest_one.py AAPL_10-K_FY2023   # single filing (resets collection)

uv run python eval/run.py                      # RETRIEVAL scoreboard (Recall@K, MRR)
```

**Checkpointing:** `data/ingest_manifest.json` stores each filing's PDF hash + a config
signature (parser version, chunker, size, overlap, prefix, clean, model). A filing is skipped
only when both the document *and* the settings are unchanged, so an interrupted run resumes.

**Fault tolerance:** a filing that fails is written to `data/ingest_failures.json` (dead letter)
and the run continues.

> Changing `PARSER_VERSION` in `config.py` invalidates the signature and forces re-ingestion.

---

## 3. Sprint 3 — chunking sweeps (these change stored chunks → re-ingest required)

```powershell
# chunk size sweep   (measured: 700 -> MRR 0.162 | 1000 -> 0.457 | 1400 -> 0.352)
$env:CHUNK_CHARS="700";  uv run python scripts/ingest_all.py --reset; uv run python eval/run.py
$env:CHUNK_CHARS="1400"; uv run python scripts/ingest_all.py --reset; uv run python eval/run.py

# chunker sweep      (measured: naive 0.457 | structured 0.358 | structured+prefix 0.244)
$env:CHUNKER="structured"; uv run python scripts/ingest_all.py --reset; uv run python eval/run.py
$env:CONTEXT_PREFIX="0";   uv run python scripts/ingest_all.py --reset; uv run python eval/run.py

# Stage-2 Clean      (measured: hurts — strips company names; MRR 0.716 -> 0.509)
$env:CLEAN_TEXT="1"; uv run python scripts/ingest_all.py --reset; uv run python eval/run.py

# embedding model    (768-dim model re-embeds everything)
$env:EMBED_MODEL="BAAI/bge-base-en-v1.5"; uv run python scripts/ingest_all.py --reset; uv run python eval/run.py

Remove-Item Env:CHUNK_CHARS, Env:CHUNKER, Env:CONTEXT_PREFIX, Env:CLEAN_TEXT, Env:EMBED_MODEL
```

---

## 4. Sprint 4 — retrieval ablations (query-time only → **no re-ingest needed**)

```powershell
$env:USE_FILTERS="0"; uv run python eval/run.py     # without company/year metadata filtering
$env:USE_SPARSE="0";  uv run python eval/run.py     # dense only (no BM25 / RRF fusion)
$env:USE_RERANK="0";  uv run python eval/run.py     # without cross-encoder reranking

$env:RERANK_CANDIDATES="25"; uv run python eval/run.py           # measured: worse (MRR 0.670)
$env:RERANK_MODEL="cross-encoder/ms-marco-MiniLM-L-6-v2"; uv run python eval/run.py
$env:HYBRID_PREFETCH="100"; uv run python eval/run.py            # top-N per retriever pre-fusion

Remove-Item Env:USE_FILTERS, Env:USE_SPARSE, Env:USE_RERANK, Env:RERANK_CANDIDATES, `
            Env:RERANK_MODEL, Env:HYBRID_PREFETCH
```

---

## 5. Sprint 5 — generation and serving

```powershell
# ask one question from the CLI (slow: reloads models each run)
uv run python scripts/ask.py "What was Apple's net income in FY2023?"
uv run python scripts/ask.py --show-context "What was NVIDIA's revenue in FY2024?"

# the web UI + JSON API  ->  http://localhost:8000
uv run uvicorn api.main:app --port 8000

# GENERATION scoreboard (answer correctness / citations / refusal rate)
uv run python eval/run_generation.py

# try a different LLM or answer length
$env:LLM_MODEL="Qwen/Qwen2.5-3B-Instruct"; uv run python eval/run_generation.py
$env:LLM_MAX_NEW_TOKENS="120"; uv run python scripts/ask.py "..."
$env:DEVICE="cpu"; uv run python scripts/ask.py "..."        # force CPU
Remove-Item Env:LLM_MODEL, Env:LLM_MAX_NEW_TOKENS, Env:DEVICE
```

API endpoints:
```powershell
curl http://localhost:8000/health
curl -X POST http://localhost:8000/api/ask -H "Content-Type: application/json" `
     -d '{\"question\":\"What was Microsoft total revenue in FY2023?\"}'
```

---

## 6. Sprint 6 — tests, cache, rate limiting

```powershell
uv run pytest tests/ -q                     # 58 unit tests
uv run pytest tests/ -v                     # verbose
uv run pytest tests/test_text_clean.py -q   # the Clean-stage regression tests

curl http://localhost:8000/api/stats        # cache hit rate + rate-limit config
```

Tune the cache / limiter (server env vars — set before starting uvicorn):
```powershell
$env:SEMANTIC_CACHE="0"              # disable the semantic cache
$env:SEMANTIC_CACHE_THRESHOLD="0.99" # stricter "same question" match (default 0.97)
$env:SEMANTIC_CACHE_TTL="600"        # seconds (default 3600)
$env:RATE_LIMIT_REQUESTS="100"       # per window (default 30)
$env:RATE_LIMIT_WINDOW_S="60"
uv run uvicorn api.main:app --port 8000
```

---

## 7. Sprint 7 — observability, CI gate, feedback loop

```powershell
# REGRESSION GATE — exits non-zero if retrieval quality drops (use in CI)
uv run python eval/ci_check.py
uv run python eval/ci_check.py --update     # record current scores as the new baseline

# recent request traces: what was retrieved, in what order, and how long it took
curl "http://localhost:8000/api/traces?limit=5"

# aggregate metrics from those traces: p50/p95/p99 latency, tokens per answer
curl http://localhost:8000/api/metrics
uv run python -m observability.metrics        # same, formatted for the terminal

# submit feedback (the UI's thumbs buttons call this)
curl -X POST http://localhost:8000/api/feedback -H "Content-Type: application/json" `
     -d '{\"trace_id\":\"abc123\",\"question\":\"q\",\"answer\":\"a\",\"rating\":\"down\"}'

# turn thumbs-down answers into candidate golden cases (needs human verification after)
uv run python -c "import sys; sys.path.insert(0,'.'); from observability import feedback; print(feedback.export_candidates())"
```

Artifacts produced:
| Path | Contents |
|---|---|
| `data/traces/traces_YYYYMMDD.jsonl` | one line per request: filters, retrieved chunks + scores, answer, timings |
| `data/feedback.jsonl` | thumbs up/down linked to `trace_id` |
| `data/golden/candidates_from_feedback.jsonl` | thumbs-down exported in golden-set shape |
| `data/eval/eval_*.json`, `generation_*.json` | timestamped scoreboard runs |
| `data/eval/baseline.json` | thresholds used by the CI gate |

---

## 7b. Sprint 8 — auth, permissions, conversation, general questions

```powershell
# ask as different users and watch permissions apply
curl -X POST http://localhost:8000/api/ask -H "Content-Type: application/json" `
  -H "Authorization: Bearer demo-guest-key" `
  -d '{\"question\":\"What were Meta total costs and expenses in FY2022?\"}'
# -> "I don't know" (guest is Apple-only) instead of a fabricated Meta figure

# multi-turn conversation: pass the same session_id
curl -X POST http://localhost:8000/api/ask -H "Content-Type: application/json" `
  -H "Authorization: Bearer demo-admin-key" `
  -d '{\"question\":\"What was Apple net income in FY2023?\",\"session_id\":\"s1\"}'
curl -X POST http://localhost:8000/api/ask -H "Content-Type: application/json" `
  -H "Authorization: Bearer demo-admin-key" `
  -d '{\"question\":\"What about 2022?\",\"session_id\":\"s1\"}'
# -> rewritten to "What was Apple's net income in FY2022?" before retrieval

# inspect / clear a conversation
curl http://localhost:8000/api/session/s1
curl -X POST http://localhost:8000/api/session/clear -H "Content-Type: application/json" `
  -d '{\"session_id\":\"s1\"}'

# manage users (API key is shown ONCE; only its hash is stored)
uv run python -c "import sys; sys.path.insert(0,'.'); from auth import users; print(users.add_user('bob','Bob',['NVDA','META']))"
```

Question routing: financial/company questions take the **grounded RAG** path (cited, refuses when
unsupported); clearly general ones ("what is 2+2", "who is the president") are answered from model
knowledge and **labelled** `(General knowledge — not from the filings.)`. When intent is unclear the
router defaults to RAG, because a financial question answered without grounding is the dangerous error.

---

## 8. Environment variable reference

| Variable | Default | Effect | Re-ingest? |
|---|---|---|---|
| `QDRANT_URL` | `http://localhost:6333` | `local` = embedded fallback | no |
| `PARSER_VERSION` | `2` (in config.py) | bump to force re-parse | **yes** |
| `CHUNKER` | `naive` | `structured` = line-aware + prefix | **yes** |
| `CHUNK_CHARS` | `1000` | chunk size | **yes** |
| `CHUNK_OVERLAP` | `150` | sliding-window overlap | **yes** |
| `CONTEXT_PREFIX` | `1` | structured chunker header | **yes** |
| `CLEAN_TEXT` | `0` | Stage-2 boilerplate removal (measured harmful) | **yes** |
| `EMBED_MODEL` | `BAAI/bge-small-en-v1.5` | dense embedder | **yes** |
| `USE_FILTERS` | `1` | company/year metadata filtering | no |
| `USE_SPARSE` | `1` | BM25 + RRF fusion | no |
| `HYBRID_PREFETCH` | `50` | top-N per retriever before fusion | no |
| `USE_RERANK` | `1` | cross-encoder reranking | no |
| `RERANK_MODEL` | `BAAI/bge-reranker-base` | reranker | no |
| `RERANK_CANDIDATES` | `10` | shortlist size to rerank | no |
| `LLM_MODEL` | `Qwen/Qwen2.5-1.5B-Instruct` | generator | no |
| `LLM_MAX_NEW_TOKENS` | `220` | answer length cap | no |
| `DEVICE` | auto (`cuda` if available) | force `cpu`/`cuda` | no |
| `SEMANTIC_CACHE` | `1` | enable semantic cache | no |
| `SEMANTIC_CACHE_THRESHOLD` | `0.97` | cosine similarity for a cache hit | no |
| `SEMANTIC_CACHE_TTL` | `3600` | cache entry lifetime (s) | no |
| `RATE_LIMIT_REQUESTS` | `30` | requests per window | no |
| `RATE_LIMIT_WINDOW_S` | `60` | window length (s) | no |
| `REQUIRE_AUTH` | `1` | require `Authorization: Bearer <key>` on /api/ask | no |
| `CONVERSATION_WINDOW` | `6` | previous turns used to resolve a follow-up | no |

---

## 9. Troubleshooting

| Symptom | Fix |
|---|---|
| `failed to connect to the docker API` | Start Docker Desktop, then `docker compose up -d` |
| Docker won't start: "lingering processes" | `Get-Process -Name "*docker*" \| Stop-Process -Force`, then start Docker Desktop |
| Port 8000 already in use | `taskkill /F /IM python.exe` |
| SSL / certificate errors on model download | Handled by `truststore` in `config.py` (corporate TLS proxy) |
| `torch.cuda.is_available()` is False | `uv sync` — the CUDA wheel is pinned via `[tool.uv.sources]` |
| Manual `uv pip install` keeps reverting | Expected: `uv run` re-syncs to `uv.lock`. Declare it in `pyproject.toml` |
| Ingest interrupted | Just re-run `scripts/ingest_all.py` — it resumes from the manifest |
| Mixed config signatures in the manifest | A previous run was interrupted; re-run to finish, or `--reset` for a clean rebuild |
| Answers are slow (~3 min) | GPU not in use — check `torch.cuda.is_available()` |
| CLI feels slow but the server is fast | Expected: the CLI reloads models each run; the server loads once at startup |

---

## 10. Full rebuild from nothing

```powershell
docker compose down -v                            # wipe the vector data too
docker compose up -d
uv run python ingestion/fetch/fetch_edgar.py
uv run python ingestion/fetch/html_to_pdf.py
uv run python scripts/ingest_all.py --reset
uv run python eval/run.py
uv run python eval/run_generation.py
uv run python eval/ci_check.py --update

uv run uvicorn api.main:app --port 8000
```

---

## 11. QUICK START — run the application (copy/paste)

Everything below is run from `D:\Rag` in PowerShell.

### Step 1 — is anything already running?

```powershell
cd D:\Rag
$env:UV_LINK_MODE = "copy"

docker compose ps                                   # is Qdrant up?
curl http://localhost:6333/collections/filings      # does it have data?
curl http://localhost:8000/health                   # is the API already up?
```

- `curl http://localhost:8000/health` responds → **already running**, just open the browser.
- Qdrant shows `running` + points → **skip to Step 3**.
- Nothing responds → do Step 2.

### Step 2 — start the infrastructure

```powershell
# Start Docker Desktop from the Start menu first, wait for the whale icon, then:
docker version                 # you need BOTH "Client" and "Server" sections
docker compose up -d           # start Qdrant
docker compose ps              # rag_qdrant -> "running"
```

### Step 3 — start the application

```powershell
uv run uvicorn api.main:app --port 8000
```

Wait for `Application startup complete` (~60–90 s while the embedder, BM25, reranker and LLM
load). **Leave this window open** — closing it stops the app.

### Step 4 — use it

Open **http://localhost:8000** and try these in order:

| # | Ask this | What to look for |
|---|---|---|
| 1 | *What was Apple's net income in FY2023?* | `$96,995 million [AAPL_10-K_FY2023, p.28]` |
| 2 | *What about 2022?* | Tag: **follow-up → "What was Apple's net income in FY2022?"** — conversation memory |
| 3 | *Should I buy Microsoft stock?* | Refused in **0.0s** (blocked before the LLM runs) |
| 4 | *What is today's date?* | Tag **system** — from the server clock, not the filings |
| 5 | *Who is Narendra Modi?* | Tag **general knowledge**, clearly labelled as not from the filings |
| 6 | *What is 2+2?* | Tag **general knowledge** |
| 7 | Repeat question 1 | Tag **cached**, ~0.04 s |
| 8 | Switch user to **Guest — Apple only**, ask *What were Meta's total costs and expenses in FY2022?* | **"I don't know"** — permissions block it |
| 9 | Switch back to **Admin**, ask the same | `$87,665 million [META_10-K_FY2022, p.69]` |

Steps **8 vs 9** are the important pair: same question, different user, different answer.
Click **Sources (5)** on any answer to see the exact passages, and 👍/👎 to record feedback.

### Step 5 — stop

```powershell
# Ctrl+C in the uvicorn window, then (optional):
docker compose down            # stops Qdrant; your indexed data is kept
```

### If something is wrong

```powershell
# port 8000 already in use / stale server
taskkill /F /IM python.exe

# Docker not responding
docker compose up -d

# confirm the GPU is being used (answers should take ~10 s, not ~3 min)
uv run python -c "import torch; print('GPU:', torch.cuda.is_available())"

# check everything still works
uv run pytest tests/ -q            # 58 tests
uv run python eval/ci_check.py     # retrieval regression gate (exit 0 = healthy)
```

### Command line instead of the browser

```powershell
curl -X POST http://localhost:8000/api/ask `
  -H "Content-Type: application/json" -H "Authorization: Bearer demo-admin-key" `
  -d '{\"question\":\"What was Apple net income in FY2023?\"}'
```

| Demo key | Can see |
|---|---|
| `demo-admin-key` | all five companies |
| `demo-tech-key` | Apple + Microsoft |
| `demo-guest-key` | Apple only |

---

## 12. Command Prompt (cmd.exe) instead of PowerShell

Everything above is **PowerShell** syntax. If your prompt looks like `D:\Rag>` (not `PS D:\Rag>`)
you are in **cmd.exe**, where `$env:VAR = "value"` fails with:

```
The filename, directory name, or volume label syntax is incorrect.
```

Use these equivalents:

| Task | PowerShell | cmd.exe |
|---|---|---|
| Set a variable | `$env:VAR = "value"` | `set VAR=value` |
| Unset a variable | `Remove-Item Env:VAR` | `set VAR=` |
| Line continuation | `` ` `` (backtick) | `^` (caret) |
| Kill a stuck server | `taskkill /F /IM python.exe` | same |

### Start the app in cmd

```cmd
cd /d D:\Rag
set UV_LINK_MODE=copy
uv run uvicorn api.main:app --port 8000
```

`UV_LINK_MODE` only silences a cosmetic uv warning — you can skip it entirely:

```cmd
uv run uvicorn api.main:app --port 8000
```
(or)

```cmd
set UV_LINK_MODE=copy
uv run uvicorn api.main:app --port 8000
```

### Sweeps in cmd

```cmd
set CHUNK_CHARS=700
uv run python scripts/ingest_all.py --reset
uv run python eval/run.py
set CHUNK_CHARS=
```

```cmd
set USE_SPARSE=0
uv run python eval/run.py
set USE_SPARSE=
```

### curl in cmd (quoting differs)

cmd does not accept single quotes, so escape the inner double quotes with `\"`:

```cmd
curl -X POST http://localhost:8000/api/ask -H "Content-Type: application/json" -H "Authorization: Bearer demo-admin-key" -d "{\"question\":\"What was Apple net income in FY2023?\"}"
```

> Simplest option: use the **web UI at http://localhost:8000** and avoid shell quoting entirely.

### Switch to PowerShell at any time

```cmd
powershell
```
