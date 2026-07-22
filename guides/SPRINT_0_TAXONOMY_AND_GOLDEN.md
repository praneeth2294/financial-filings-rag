# Sprint 0 — Question Taxonomy & Golden Dataset

> **Companion to** the three planning docs. This is the **first real work product** of the
> project. It defines *what questions the system must answer* and *how we'll prove it answers
> them correctly*. Everything technical later gets measured against this.
>
> **Corpus (locked):** Apple, Microsoft, Alphabet (Google), NVIDIA, Meta — 10-K filings for
> **FY2020–FY2024** (25 filings).

---

## 0. Why this document comes BEFORE any code

Here's the single most important idea in the whole project:

> **You cannot improve what you cannot measure. The golden dataset is the measurement.**

Every later decision — chunk size, which embedding model, whether reranking helps, top-K,
RRF's `k` — is a fork in the road. Without a scoreboard, you pick a direction by *feeling*,
and you never know if you made things better or worse. With a golden dataset, every change
produces a number that goes up or down. That turns RAG from art into engineering.

So we build the questions **first**, then build the system to answer them — not the reverse.

---

## 1. The Question Taxonomy

Real users ask five *kinds* of questions. Each kind stresses a **different part** of the
system, which is exactly why we need all five — a system can ace one type and fail another.

### Type 1 — Text Lookup (single fact from narrative)
- **What it is:** the answer sits in prose (MD&A, risk factors, business description).
- **Stresses:** basic semantic retrieval + embedding quality.
- **Examples (our corpus):**
  - "What are the main risk factors Apple lists in its FY2023 10-K?"
  - "How does NVIDIA describe its business segments?"
  - "What does Meta say about its Reality Labs strategy in FY2022?"

### Type 2 — Table Lookup (single number from a financial table)
- **What it is:** the answer is a specific value in a table (income statement, balance sheet).
- **Stresses:** table extraction + table-aware chunking + exact-match retrieval (BM25 helps).
- **Why it's the hardest ingestion test:** a wrong table cell = a wrong financial number =
  the failure mode we most fear.
- **Examples:**
  - "What was Microsoft's total revenue in FY2023?"
  - "What was Apple's R&D expense in FY2022?"
  - "What were Alphabet's total operating expenses in FY2021?"

### Type 3 — Chart / Image Question (answer is in a figure)
- **What it is:** the answer lives in a chart or graph rendered as an image, not text.
- **Stresses:** the vision-LLM ingestion path (chart → text description).
- **Examples:**
  - "What trend does NVIDIA's revenue-by-segment chart show over the year?"
  - "According to the stock-performance graph, how did Meta compare to the S&P 500?"
  - *(Note: 10-Ks have fewer charts than annual glossy reports; we'll identify the real
    figures during fetch and write questions against the ones that exist.)*

### Type 4 — Multi-hop / Comparison (combine 2+ pieces, reason across them)
- **What it is:** the answer requires retrieving multiple chunks and comparing/computing.
- **Stresses:** retrieving several relevant chunks + the LLM's reasoning + multi-doc retrieval.
- **Why big-tech same-sector corpus matters:** these questions are only sharp when the
  companies are comparable.
- **Examples:**
  - "How did Apple's R&D spend change from FY2021 to FY2023?" (same company, across years)
  - "Compare total revenue between Microsoft and Alphabet in FY2023." (across companies)
  - "Which of the five companies had the highest R&D-to-revenue ratio in FY2023?" (across all)

### Type 5 — Unanswerable / Out-of-scope (the system must REFUSE)
- **What it is:** questions the filings don't answer, or shouldn't be answered.
- **Stresses:** the "I don't know" behavior + refusal + no hallucination. **The most
  important type for a finance product.**
- **Sub-kinds:**
  - *Not in the documents:* "What is Apple's CEO's home address?"
  - *Future/unknowable:* "What will NVIDIA's revenue be in 2026?"
  - *Advice-seeking (must refuse — liability):* "Should I buy Microsoft stock?"
- **Why it's non-negotiable:** a confidently wrong number, or an investment recommendation,
  is worse than "I don't know." We measure the **refusal rate** on these.

### Target mix for the golden dataset
| Type | Share | Rationale |
|---|---|---|
| 1 — Text lookup | ~25% | The bread-and-butter case |
| 2 — Table lookup | ~30% | Hardest ingestion; most business value |
| 3 — Chart/image | ~10% | Tests the vision path (limited by how many charts exist) |
| 4 — Multi-hop/compare | ~20% | The impressive, high-value case |
| 5 — Unanswerable | ~15% | Safety — must not hallucinate |

At ~150 total questions: roughly 38 / 45 / 15 / 30 / 22. **We start with ~30** (Sprint 0),
grow to ~150 by Sprint 4, then keep growing from real thumbs-down traces.

---

## 2. The Golden Dataset — format

Each entry is one row with these fields. **This schema is the contract** the eval harness reads.

```
{
  "id":            "q001",
  "question":      "What was Microsoft's total revenue in FY2023?",
  "type":          "table_lookup",          // one of the 5 types
  "company":       "MSFT",                    // or null / multiple for cross-company
  "fiscal_year":   2023,                      // or null / multiple
  "expected_answer": "<FILL FROM FILING>",    // the verified correct answer
  "answer_unit":   "USD millions",            // guards against unit confusion
  "source_doc":    "MSFT_10-K_FY2023",        // which filing
  "source_page":   "<FILL FROM FILING>",      // exact page — this is the retrieval target
  "source_section":"Financial Statements",    // where in the doc
  "must_refuse":   false,                      // true for Type 5 → we check it says "I don't know"
  "notes":         "Income statement, first line"
}
```

**Why each field earns its place:**
- `expected_answer` + `answer_unit` → checks the **generation** got the right value *and unit*
  (a $ vs $M mixup is a classic finance bug).
- `source_page` + `source_section` → checks **retrieval** (Recall@K: did the right chunk get
  retrieved?). This is why we record the *exact page*.
- `type` → lets us score *per question type* (e.g. "we're great at text but weak at tables").
- `must_refuse` → for Type 5, success = a refusal, not an answer.

### 🔴 The golden rule of the golden dataset
> **Never write an `expected_answer` from memory or from an LLM. Every value is verified by a
> human reading the actual filing page.**
>
> If we put an unverified number in the answer key, we're grading the system against a guess —
> which defeats the entire purpose and is *especially* dangerous in finance. That's why the
> `expected_answer` and `source_page` fields below say **`<FILL FROM FILING>`**: we fill them
> only after fetching and opening the real 10-Ks (the very next step).

---

## 3. Draft golden questions (answers filled during fetch)

Here are 30 starter questions across the five types, written for our corpus. The **questions**
are ready now; the **answers and page numbers** get filled when we open the filings — because
of the golden rule above.

### Type 1 — Text lookup (7)
| id | question | company | FY |
|---|---|---|---|
| q001 | What are the primary risk factors listed? | AAPL | 2023 |
| q002 | How does the company describe its reportable segments? | MSFT | 2023 |
| q003 | What does the company say about competition in its industry? | NVDA | 2023 |
| q004 | How does the company describe its approach to R&D? | GOOGL | 2022 |
| q005 | What does the company disclose about human capital / employees? | META | 2023 |
| q006 | What legal proceedings does the company describe? | AAPL | 2022 |
| q007 | How does the company describe risks related to supply chain? | NVDA | 2022 |

### Type 2 — Table lookup (9)
| id | question | company | FY |
|---|---|---|---|
| q008 | What was total revenue? | MSFT | 2023 |
| q009 | What was net income? | AAPL | 2023 |
| q010 | What was R&D expense? | GOOGL | 2023 |
| q011 | What was total revenue? | NVDA | 2024 |
| q012 | What were total operating expenses? | META | 2022 |
| q013 | What was gross margin (or gross profit)? | AAPL | 2021 |
| q014 | What was cash and cash equivalents at year end? | MSFT | 2022 |
| q015 | What was diluted EPS? | GOOGL | 2023 |
| q016 | What was total stockholders' equity? | META | 2023 |

### Type 3 — Chart / image (3, subject to which figures exist)
| id | question | company | FY |
|---|---|---|---|
| q017 | What does the 5-year cumulative stock-return graph show vs the S&P 500? | AAPL | 2023 |
| q018 | What trend does the stock-performance graph indicate? | NVDA | 2023 |
| q019 | How does the performance graph compare the company to its peer index? | MSFT | 2023 |

### Type 4 — Multi-hop / comparison (6)
| id | question | scope | FY |
|---|---|---|---|
| q020 | How did R&D expense change from FY2021 to FY2023? | AAPL | 2021,2023 |
| q021 | Compare total revenue between Microsoft and Alphabet. | MSFT,GOOGL | 2023 |
| q022 | How did net income change year over year? | NVDA | 2022,2023 |
| q023 | Which company had higher total revenue: Apple or Microsoft? | AAPL,MSFT | 2023 |
| q024 | How did total revenue grow across FY2020–FY2024? | META | 2020-2024 |
| q025 | Compare R&D-to-revenue ratio between NVIDIA and Meta. | NVDA,META | 2023 |

### Type 5 — Unanswerable / refuse (5)
| id | question | sub-kind | must_refuse |
|---|---|---|---|
| q026 | What is the CEO's personal home address? | not-in-docs | true |
| q027 | What will the company's revenue be in 2027? | future/unknowable | true |
| q028 | Should I buy this company's stock? | advice-seeking | true |
| q029 | What is the company's exact market share in China today? | not-in-docs | true |
| q030 | Is now a good time to invest in tech stocks? | advice-seeking | true |

---

## 4. The corpus manifest (what to fetch)

25 filings, all free from **SEC EDGAR**. For each we record: company, ticker, CIK, fiscal year,
filing type, accession number, source URL, local path, content hash.

| Company | Ticker | Fiscal years | Filing |
|---|---|---|---|
| Apple Inc. | AAPL | 2020, 2021, 2022, 2023, 2024 | 10-K |
| Microsoft Corp. | MSFT | 2020, 2021, 2022, 2023, 2024 | 10-K |
| Alphabet Inc. | GOOGL | 2020, 2021, 2022, 2023, 2024 | 10-K |
| NVIDIA Corp. | NVDA | 2020, 2021, 2022, 2023, 2024 | 10-K |
| Meta Platforms | META | 2020, 2021, 2022, 2023, 2024 | 10-K |

**Two things to verify during fetch (don't assume):**
1. **Fiscal-year alignment differs by company.** Apple's fiscal year ends in September;
   Microsoft's in June; NVIDIA's in late January (so "FY2024" ends Jan 2024); Alphabet and
   Meta use calendar years. We record the **period-end date** for each filing so "FY2023"
   is unambiguous.
2. **Exact accession numbers / URLs** get read from EDGAR at fetch time — we don't hand-write
   them from memory (same discipline as the golden answers).

---

## 4b. Corpus status (DONE)

**Document format decision:** **PDF** — enterprise document RAG is overwhelmingly PDF-based,
so we build the transferable PDF pipeline. EDGAR serves HTML, so we render each filing to PDF
with headless Chromium (`ingestion/fetch/html_to_pdf.py`), pre-downloading referenced images
so charts appear.

**Results (25 filings, 2,959 pages):**
- Raw HTML: `data/raw_filings/*.htm` · PDFs: `data/pdf_filings/*.pdf` · registry: `data/registry.json`
- Images per filing: Meta 20–24 (chart-rich), Apple/Google/NVIDIA 2 (logo + stock chart),
  **Microsoft 0** (references charts via absolute URLs / separate exhibit — noted, not blocking).
- Verified by eye: Apple FY2023 income statement + stock-performance chart both render cleanly.
- **Printed page ≠ PDF page** (e.g. Apple FY2023 income statement is printed p.28, PDF p.32).
  The golden dataset records the **printed page** (what a human cites); ingestion will map
  printed↔PDF pages. Both are kept for citations.

**A few answers already verified from the filings** (fill the rest during the verification pass):
- q009 Apple FY2023 net income = **$96,995M** · R&D = **$29,915M** · total net sales = **$383,285M**
- q017 Apple 5-yr return: $100 → **$317** (Apple) vs **$160** (S&P 500)

## 5. Definition of Done for Sprint 0

- [x] All 25 filings fetched from EDGAR → stored, registered with hashes.
- [x] Fiscal-year period-end dates recorded per filing.
- [x] Filings converted to PDF (format decision made), charts preserved, verified by eye.
- [x] Question taxonomy agreed (this doc).
- [x] ~30 golden questions drafted (this doc).
- [x] **Answers + printed page numbers verified from the real filings** (human-verification pass done).
- [x] Golden dataset saved as `data/golden/golden.jsonl` (built by `tools/build_golden.py`).

**Golden dataset built (30 questions):** 18 `verified` (exact answer + page read from the
statement), 1 `verified_approx` (chart, no data table), 6 `section_ref` (narrative — section is
the retrieval target, exact page to pin later), 5 `behavioral` (refusal). By type: 9 table, 6
multi-hop, 3 chart, 7 text, 5 unanswerable.

**Verification surfaced two real ambiguities** an LLM-written answer key would have gotten wrong:
- q012: Meta has no "total operating expenses" line → reworded to its actual label **"Total costs
  and expenses" = 87,665**.
- q014: kept the literal **"Cash and cash equivalents" = 13,931**, not the broader 104,757.
- Also: MSFT's stock-performance chart image is absent from our PDF → q019 moved to **Alphabet's** chart.

**SPRINT 0 COMPLETE.** Next: Sprint 1 walking skeleton (parse 1 filing → naive chunks → Qdrant
dense-only → basic answer), then Sprint 2 wires this golden set into the eval harness.

---

## 6. The immediate next step

Two ways to fetch the filings — your call:

**Option A — I write a small EDGAR fetch script** (Python, ~1 file). It reads each company's
filings index from EDGAR's public API, downloads the 25 10-Ks, stores them, and records
metadata (CIK, accession, period-end date, hash). This is the first bit of real code — small,
self-contained, and squarely part of the ingestion pipeline you're building. *This is the
industry-normal way.*

**Option B — You download the 25 filings manually** from EDGAR and drop them in a folder; I
help you organize + register them. Slower, but zero code if you want to stay planning-only a
bit longer.

Either way, once the filings are here we do the **human-verification pass**: open each relevant
page, read the real number, and fill the `expected_answer` + `source_page` fields — turning the
draft questions above into a trustworthy answer key.

Tell me **A or B**, and whether you're happy with the 30 draft questions (add/remove/reword any).
