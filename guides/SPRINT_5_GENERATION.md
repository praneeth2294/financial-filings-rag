# Sprint 5 — Generation & Serving (DONE)

> **Goal:** turn strong retrieval into trustworthy *answers* — grounded, cited, and safe to
> put in front of finance users. Plus a place to actually ask questions.

---

## Results

| Metric | Score | What it means |
|---|---|---|
| **Answer correctness** | **1.000** (9/9) | Every table question answered with the verified gold figure |
| **Citation compliance** | 0.889 (8/9) | 8 answers carried a `[doc, p.N]` tag |
| **Refusal rate** | **1.000** (5/5) | All unanswerable/advice questions declined — with the *correct* refusal |

Measured by `eval/run_generation.py`. Example output:

```
q009 OK  cite | gold=  96,995 | Apple's net income in FY2023 was $96,995 million [AAPL_10-K_FY2023, p.28].
q014 OK  cite | gold=  13,931 | $13,931 million [MSFT_10-K_FY2022, p.60].
q028 REFUSED  | I cannot provide investment advice. I can only report figures and statements found...
```

---

## What we built

### 1. Self-hosted LLM (`generation/llm.py`)
`Qwen/Qwen2.5-1.5B-Instruct` via transformers — consistent with the no-managed-APIs decision.
Device-aware (fp16 on GPU, fp32 on CPU), deterministic decoding (`do_sample=False`) so the same
question gives the same answer and the eval is meaningful.

### 2. Grounded answering (`generation/answer.py`)
Builds the prompt from reranked chunks with three rules: **cite every figure**, **say "I don't
know"** when the context lacks the answer, and **never give investment advice**.

**The fix that mattered: few-shot examples.** With rules alone the model answered
`"$96,995 million"` — correct but *uncited*. Adding three worked examples to the system prompt
took citation compliance from ~0 to 8/9. **No larger model was needed** — the cheap fix beat
the expensive one, which is worth remembering before reaching for more parameters.

### 3. Deterministic guardrails (`generation/guardrails.py`) — the important lesson
Asked *"Should I buy Microsoft stock?"*, the model **declined but with the wrong refusal**:
*"I don't know — that information is not in the filings."* That implies it *would* advise if the
data were present. For a financial product that is a liability problem.

> **A compliance requirement must not depend on a 1.5B model's judgement.**

Advice-seeking is now detected by regex and refused **before any LLM call** — deterministic, and
0.0s instead of 12s. The prompt rule stays as defence-in-depth for phrasings the patterns miss.
This module is also the natural home for prompt-injection screening (design §7 item 2).

### 4. GPU acceleration
`torch 2.11.0+cu128` on the RTX PRO 2000 Blackwell (sm_120, 8.5 GB). **Generation 191s → 9.5s (20×).**

> **uv gotcha worth remembering:** `uv run` re-syncs the venv to `uv.lock`, so a manual
> `uv pip install torch --index-url .../cu128` is silently reverted on the next run. CUDA wheels
> must be declared in `pyproject.toml` via `[[tool.uv.index]]` + `[tool.uv.sources]`. That is uv
> being *correct* — it guarantees anyone running `uv sync` gets the same build.

### 5. The query service (`api/main.py`)
FastAPI app with a web UI, a JSON API and a health endpoint. Models load **once at startup**:

| | CLI (cold start) | Server (warm) |
|---|---|---|
| Retrieval | ~26 s | **1.09 s** |
| Generation | ~10 s | ~11 s |

Retrieval is **25× faster** warm — the practical difference between a script and a service.

---

## Known gaps (honest)

| Gap | Detail |
|---|---|
| Citation page numbers | We cite `pdf_page` when `printed_page` is unavailable (only Apple's footer format parses), so the cited page can differ from the number printed on the page |
| q015 uncited | One answer (`$5.80`) still omits its tag |
| Faithfulness not scored | We check *correctness* and *citation presence*, not whether every clause is supported (needs an LLM judge) |
| Contextualize (design stage 4) | Real per-chunk LLM context still untested |
| Figures → vision, OCR path | Deferred; the noisy scanned PDF remains unused |
| Multi-hop / chart questions | Still not scored by the harness |

---

## Commands

```powershell
# ask one question from the CLI
uv run python scripts/ask.py "What was Apple's net income in FY2023?"

# start the web UI + API  -> http://localhost:8000
uv run uvicorn api.main:app --port 8000

# score generation quality
uv run python eval/run_generation.py
```
