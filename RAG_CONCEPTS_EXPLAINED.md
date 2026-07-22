# RAG Concepts Explained — Every Term, Plainly

> **How to read this:** Every concept below follows the same 3-part structure you asked for:
> **① What it means** · **② Why we use it / what it's for** · **③ Types & which to use, when and why.**
>
> Read top to bottom the first time — each concept builds on the previous one.
> Analogies are used deliberately; the goal is understanding, not jargon.

---

## The one-paragraph mental model (read this first)

A RAG system answers questions by **finding the right pieces of your documents, then letting
an LLM read those pieces and write the answer.** Everything technical below is in service of
one goal: **"given a question, find the best few chunks of text out of possibly millions."**
Embeddings turn text into numbers so a computer can compare meaning. An *index* makes that
comparison fast. *BM25* compares by keywords instead of meaning. *Hybrid + fusion* combines
both. *Reranking* double-checks the shortlist. That's the entire story — the rest is detail.

---

# PART A — Turning text into something searchable

## 1. Embeddings (a.k.a. vectors / embedding space)

**① What it means.**
An embedding is a list of numbers (e.g. 1,536 of them) that represents the *meaning* of a piece
of text. A model reads "the cat sat on the mat" and outputs something like
`[0.12, -0.44, 0.98, ...]`. Text with **similar meaning gets similar numbers**. You can picture
each embedding as a **point in space** — "dog" and "puppy" land close together; "dog" and
"tax return" land far apart. That space is called the **embedding space** or **latent space**.

**② Why we use it.**
Computers can't compare meaning directly, but they *can* compare numbers. By turning every chunk
of your documents into a point in space, "find text similar to this question" becomes "find the
nearest points to this question's point" — a math problem a computer solves fast. This is the
foundation of **semantic search**: matching by meaning, not exact words. So a question about
"earnings" can find a chunk that says "net income" even though the words differ.

**③ Types & which to use.**
The "type" choice here is **which embedding model** produces the numbers — covered in section 8.
The key property: an embedding is **dense** (every number is meaningful, values everywhere) as
opposed to **sparse** (mostly zeros — see BM25 in section 5).

---

## 2. Vector search & ANN (Approximate Nearest Neighbour)

**① What it means.**
**Vector search** = "given the question's embedding, find the chunks whose embeddings are
closest to it." **Nearest Neighbour** literally means the closest points in the space.
**Approximate** (ANN) means we accept "very close to the closest" instead of "provably the exact
closest," in exchange for being **hundreds of times faster**.

**② Why we use it.**
If you have 5 million chunks, checking the question against every single one (exact search) is
too slow for a chatbot answering in real time. ANN uses a clever **index** (section 4) to skip
almost all of them and still return nearly the right answers. You trade a tiny bit of accuracy
(you might miss the #1 result and get the #2 instead) for the speed that makes 10k users possible.

**③ Types & which to use.**
- **Exact search** (a.k.a. Flat) — check everything. Use only for **small** corpora (< ~50k
  chunks) or when 100% recall is mandatory.
- **Approximate search (ANN)** — use an index (HNSW/IVF/LSH). Use for **anything at scale**.
  This is the default for production.

---

## 3. Distance / similarity metrics (Cosine, Dot Product, Euclidean)

**① What it means.**
The rule for measuring "how close are two points/vectors." Your PDF drew these:
- **Cosine similarity** — measures the **angle** between two vectors, ignoring their length.
  Two vectors pointing the same direction = similarity 1 (identical meaning); perpendicular = 0.
- **Dot product** — like cosine but **also** rewards longer vectors (magnitude matters).
- **Euclidean distance** — straight-line distance between the two points (ruler distance).

**② Why we use it.**
This is the actual number that decides "chunk A is more relevant than chunk B." Retrieval ranks
chunks by this score. The choice affects results.

**③ Types & which to use.**
- **Cosine** — the **default for text embeddings**, because we care about *direction* (meaning),
  not how "long" the vector is. Use this unless told otherwise.
- **Dot product** — use when your embedding model was **trained for it** (some are). If embeddings
  are normalized (rescaled to length 1), dot product and cosine give the same ranking.
- **Euclidean** — rarely used for modern text embeddings; more common in image/other domains.
- **Rule of thumb:** use whatever the **embedding model's documentation recommends** — they're
  trained with a specific metric in mind. For most text models that's cosine.

---

# PART B — Making search fast: INDEX TYPES

An **index** is a data structure that organizes your millions of vectors so search doesn't have
to check them all. Your PDF listed four types. Here's each with when to use it.

## 4. Vector index types — Flat, LSH, IVF, HNSW

**① What "index" means.**
Same idea as a book's index: instead of reading every page to find a topic, you jump to the right
place. A vector index pre-organizes points so the search can **skip** most of them.

**② Why we use it.**
Without an index, search is O(N) — time grows linearly with corpus size, unusable at millions of
chunks. An index makes search roughly O(log N) or better. This is *the* enabler of scale.

**③ The four types & which to use, when and why.**

| Index | How it works (plain) | Speed | Recall (accuracy) | Memory | Use when |
|---|---|---|---|---|---|
| **Flat (brute force)** | Compares the query to **every** vector. No shortcuts. | Slowest | **Perfect (100%)** | Low | Small corpora (<~50k vectors) or when you must never miss. Also the baseline to measure others against. |
| **LSH** (Locality-Sensitive Hashing) | Hashes similar vectors into the same "buckets"; only searches matching buckets. | Fast | Medium (tunable) | Medium | Rarely the best choice today; historically important. Mostly superseded by HNSW. |
| **IVF** (Inverted File) | Clusters vectors into groups; at query time searches only the nearest few clusters.(partitions the entire vector space into distinct clusters, each with a central point (centroid). During a query, the system identifies which centroids are closest to the user's prompt and only searches for relevant chunks inside those specific clusters) | Fast | Good (tunable via `nprobe`) | Medium | **Very large** corpora (10M+), especially with quantization to save memory. Needs a "training" step on your data. |
| **HNSW** (Hierarchical Navigable Small World) | Builds a **multi-layer graph** of vectors; search "hops" from node to node getting closer each step, like navigating a subway map from express lines down to local stops. | **Fast** | **Very high** | **High** (graph in RAM) | **The default for most production RAG** (up to ~10M vectors). Best speed/recall tradeoff. |

**Which we'll use and why:** **HNSW.** At our scale (thousands to low-millions of chunks) it gives
near-perfect recall with millisecond latency. Its only downside is memory (the graph lives in RAM),
which is fine at our size. We'd only switch to **IVF + quantization** if the corpus grew to tens of
millions of vectors and RAM became the constraint. **Flat** stays useful as the "ground truth" we
compare against when tuning.

**HNSW knobs you'll hear about (don't panic):** `M` (how many links per node — higher = better
recall, more memory), `efConstruction` (effort when building), `efSearch` (effort when querying —
higher = better recall, slower). Defaults are usually fine; the eval harness tells us if we need
to change them.

---

# PART C — The other way to search: KEYWORDS

Embeddings match by *meaning*. But sometimes you need exact-word matching — a ticker symbol,
a product name, a specific line item. That's what this part is about.

## 5. TF-IDF and BM25 (sparse / lexical / keyword search)

**① What it means.**
These score how well a document matches a query **by the actual words**, not meaning.
- **TF-IDF** = **Term Frequency × Inverse Document Frequency**. Two intuitions combined:
  - *Term Frequency*: a word that appears **often in this document** is important to it.
  - *Inverse Document Frequency*: a word that appears in **few documents overall** is more
    distinctive (e.g. "amortization" is more telling than "the").
  - Multiply them: a word ranks a document highly if it's **frequent here but rare everywhere else.**
- **BM25** = a smarter, industry-standard upgrade of TF-IDF. It adds two fixes:
  - **Saturation**: the 10th occurrence of a word shouldn't count as much as the 1st (diminishing
    returns), controlled by a knob `k1`.
  - **Length normalization**: long documents naturally contain more words, so BM25 discounts for
    length, controlled by a knob `b` (typically 0.75).

These are called **sparse** because each document is represented by a huge vector that is
**mostly zeros** (one slot per word in the vocabulary, non-zero only for words it contains) —
the opposite of dense embeddings.

**② Why we use it.**
Semantic search has a weakness: it can "smear" exact terms. Ask for **"Form 10-K item 7A"** or a
specific number and embeddings might return something *conceptually* similar but wrong. BM25 nails
**exact matches** — names, codes, tickers, rare technical terms, numbers. In finance this matters
constantly. So we use BM25 **alongside** vector search, not instead of it.

**③ Types & which to use.**
- **TF-IDF** — the older, simpler version. Understand it as the concept; **don't ship it** as your
  ranker.
- **BM25** — the **standard choice** for keyword/lexical retrieval. Use this. (Note: your PDF's
  "Contextual Retrieval" slides say "TF-IDF" but Anthropic's real method uses **BM25** — BM25 is
  the correct production choice.)

---

## 6. Dense vs Sparse — and why HYBRID retrieval wins

**① What it means.**
- **Dense retrieval** = vector/embedding search (matches meaning).
- **Sparse retrieval** = BM25/keyword search (matches words).
- **Hybrid retrieval** = run **both** for the same query and combine the results.

**② Why we use hybrid.**
They fail in **opposite** ways, so together they cover each other's blind spots:
- Vector search finds "net income" when you asked about "earnings" — but may fumble exact codes.
- BM25 finds the exact ticker "AAPL" or "Item 1A" — but misses paraphrases.
Your PDF proved this with a Precision@K example: one retriever alone found 3/5 relevant docs; the
two **fused** found 5/5. Hybrid is now the **default** for serious production RAG.

**③ Types & which to use.**
- **Dense only** — fine for prototypes and purely conceptual Q&A.
- **Sparse only** — fine for exact-match-heavy, keyword-driven search (like classic search bars).
- **Hybrid** — **use this in production**, especially for finance where both paraphrase and exact
  terms/numbers appear. This is our choice.

---

# PART D — Combining and refining results

Now you have two ranked lists (from dense and sparse). How do you merge them, then pick the best?

## 7a. Rank Fusion — RRF (Reciprocal Rank Fusion)

**① What it means.**
A method to **merge two (or more) ranked lists into one**, using only each item's **rank position**
(1st, 2nd, 3rd…), not its raw score. The formula:
`RRF(d) = Σ over each list of  1 / (k + rank of d in that list)`.
So a chunk ranked #1 in the vector list contributes `1/(60+1)`; ranked #3 in the BM25 list adds
`1/(60+3)`. Add up a chunk's contributions across both lists → its fused score. **`k` is a
constant, standard value ≈ 60**, which softens the difference between top ranks so one list can't
totally dominate.

**② Why we use it.**
The vector score (cosine, e.g. 0.82) and the BM25 score (e.g. 14.3) are on **completely different
scales** — you can't just add them. RRF sidesteps this by using **rank position instead of raw
score**, so no fragile normalization is needed. It's simple, robust, and works remarkably well —
which is why it's the standard fusion method.

**③ Types & which to use.**
- **RRF (rank-based)** — the **default**. Robust, no tuning of score scales. Use this.
- **Weighted score fusion** (normalize each score, then blend with weights like 0.6·dense +
  0.4·sparse) — use only if you need fine control and are willing to tune the weights on your eval
  set. More powerful, more fragile.
- **Recommendation:** start with **RRF (k=60)**. Only move to weighted fusion if eval shows a clear
  gain.

---

## 7b. Reranking (and cross-encoders vs bi-encoders)

**① What it means.**
After fusion you have a shortlist (say top 25). **Reranking** re-scores that shortlist with a
**slower but much more accurate** model that reads the **query and each chunk together** and asks
"how relevant is this chunk to this exact query?" Then you keep only the **top 5–8**.

The key distinction:
- **Bi-encoder** (what your embedding model is): encodes the query and the chunk **separately**
  into vectors, then compares. Fast (you can pre-compute all chunk vectors), but it never sees the
  query and chunk *at the same time* — so it's a coarse judge.
- **Cross-encoder** (what a reranker is): feeds the query and chunk **together** into the model, which
  reads them jointly and outputs one relevance score. Far more accurate, but slow — you can't
  pre-compute, so you only run it on a small shortlist.

**② Why we use it.**
First-stage retrieval (vector + BM25) is optimized for **speed over millions of chunks**, so it's
approximate and sometimes ranks a mediocre chunk above the perfect one. Reranking is optimized for
**accuracy over a tiny shortlist**. The two-stage pattern — **retrieve many fast, rerank few
accurately** — gives you both speed and quality. It's usually the **single biggest quality jump**
after hybrid search, because the LLM only sees the top few chunks, so getting those *exactly* right
is critical.

**③ Types & which to use.**
- **No reranker** — okay for a prototype.
- **Cross-encoder reranker** — the production standard. Options:
  - **Managed** (e.g. Cohere Rerank) — easiest, an API call, very good quality. Use to ship fast.
  - **Self-hosted** (e.g. a BGE cross-encoder) — no per-call cost, you run the model. Use when you
    want control / no external calls.
- **Recommendation:** add a cross-encoder reranker in the retrieval-quality sprint; start managed
  (Cohere) to prove the value, self-host later if cost/control demands it.

---

# PART E — Choosing your models and databases

## 8. Which EMBEDDING MODEL to use, when and why

**① What it means.**
The model that turns text into the dense vector (section 1). Different models produce different
vector sizes (dimensions) and different quality/cost/speed.

**② Why the choice matters.**
It sets the **ceiling on retrieval quality** — a bad embedding model means similar meanings don't
land close together, and no reranker fully fixes that. It also drives **cost** (per-token embedding
fees) and **infra** (self-hosted models need a GPU).

**③ Types & which to use, when and why.**

| Option | Examples | Pros | Cons | Use when |
|---|---|---|---|---|
| **Managed / API** | OpenAI `text-embedding-3`, Voyage, Cohere | Top quality, zero infra, easy | Per-token cost, data leaves your network | Shipping fast, no GPU, data isn't ultra-sensitive |
| **Open / self-hosted** | BGE, E5, GTE, Nomic | No per-call cost, data stays in-house, tunable | You run/scale a GPU, more ops | Cost at scale matters, or data must stay internal |
| **Finance-tuned** | domain-adapted models | Better on financial jargon | Fewer options, more effort | Later optimization, if eval shows generic models struggle |

**How to actually decide:** don't guess. Pick 2–3 candidates, run them through the **eval harness**
(Recall@K on your golden set), and choose the best quality-per-cost. Practical default: **start with
a strong managed model** (fast to ship), switch to **self-hosted BGE/E5** if cost or data-residency
demands it. Also mind the model's **max input length** (must fit your chunk size) and **recommended
distance metric** (usually cosine).

---

## 9. Which VECTOR DATABASE to use, when and why

**① What it means.**
The system that **stores your vectors + metadata and runs the index** (HNSW etc.) to answer "find
the nearest vectors." It also filters by metadata ("only Apple, only 2023") and handles updates.

**② Why we need a dedicated one.**
You *could* store vectors in a plain database, but a vector DB gives you the ANN index, fast
similarity search, metadata filtering, and scaling out of the box. The differences between them are
about **operational simplicity vs. scale vs. features**.

**③ Types & which to use, when and why.**

| Vector DB | What it is | Best for | Watch out for |
|---|---|---|---|
| **pgvector** | An **extension to Postgres** — vectors live in a normal SQL table | Teams already using Postgres; small-to-medium corpora; when you want vectors, metadata, and app data in **one database** with real SQL joins & transactions | Not purpose-built; at very large scale / high QPS its ANN is less optimized than dedicated engines |
| **Qdrant** | A **purpose-built** open-source vector DB (Rust) | Production RAG that needs great filtered search, hybrid support, high performance; self-host or their cloud | One more service to run vs. reusing Postgres |
| **Pinecone** | **Fully managed** vector DB (SaaS) | Ship fastest with zero ops; scale without managing infra | Per-usage cost; data hosted externally; less control |
| **Weaviate / Milvus** | Feature-rich open-source vector DBs; Milvus targets **massive** scale | Milvus for **billions** of vectors; Weaviate for built-in hybrid/modules | More operational complexity; overkill at small scale |

**Which we'll use and why:**
- **If you already lean on Postgres or want simplicity → pgvector.** One database for everything
  (vectors + metadata + app data), real SQL filtering, transactions, easy backups. Perfect for our
  starting scale (thousands–low-millions of chunks). This is often the **pragmatic best first
  choice**.
- **If you want a purpose-built engine with top filtered-search performance and room to grow →
  Qdrant.** Great open-source default, self-host or managed.
- **If you want zero ops and fastest time-to-ship → Pinecone** (managed), accepting cost + external
  hosting.
- **Only reach for Milvus** at **billions** of vectors.

**My default recommendation for this project:** **start with pgvector** (simplest, one system,
covers our scale) *or* **Qdrant** if you specifically want to learn a dedicated vector engine.
Both are excellent; the eval harness works identically on either, so switching later is cheap.

---

## 10. Which GENERATION LLM to use, when and why

**① What it means.**
The model that reads the retrieved chunks and **writes the final answer** with citations.

**② Why it matters.**
It controls answer quality, faithfulness (not hallucinating), citation accuracy, and cost
(× 10k queries/day, this dominates spend).

**③ Types & which to use.**
- **Strong frontier model** (Claude / GPT-4-class) — best reasoning, faithfulness, instruction
  following. Use for the **hard** questions (multi-hop, tables, "I don't know" judgment).
- **Smaller/cheaper model** — fine for **easy** lookups. Use via **model routing**: cheap model for
  simple questions, strong model for complex ones — a big cost lever at scale.
- **Self-hosted open model** (Llama-class) — no per-call cost, data stays in-house; needs serious
  GPU infra. Use when cost/scale/data-residency demand it.
- **Recommendation:** start with one strong managed model to nail quality; add **routing** later to
  cut cost.

---

# PART F — The remaining terms from your PDF

## 11. Chunking (quick recap — full detail in the design doc)

**① What it means.** Splitting documents into bite-sized pieces ("chunks") that get embedded and
retrieved individually.
**② Why.** LLMs and embeddings have size limits, and retrieval is more precise on small focused
pieces than whole documents.
**③ Types & which to use.** Fixed-size (± overlap) → paragraph/section → sentence → topic-shift →
**semantic** (group by meaning). For finance: **structure-aware** for prose (split on headings,
~400–800 tokens, ~15% overlap) and **keep tables whole**. Never fixed-size-split a table.

---

## 12. Contextual Retrieval

**① What it means.** Before indexing, use an LLM to prepend a **short situating sentence** to each
chunk (e.g. *"This is from Apple's FY2023 income statement, $ millions"*).
**② Why.** A lone table row or paragraph often loses the context that makes it findable. The added
sentence makes each chunk **self-describing**, boosting both vector and BM25 retrieval — Anthropic
reported large accuracy gains.
**③ Types & which to use.** The main variant is **prompt caching** the whole-document part of the
prompt to cut the per-chunk LLM cost ~90%. Use contextual retrieval when chunks are small and
context-dependent — **exactly the finance case.**

---

## 13. Structured Outputs

**① What it means.** Making the LLM return data in a **fixed shape** (e.g. JSON:
`{answer, citations[], confidence}`) instead of free text — by giving it the schema, then
**validating** the output and **retrying** if it's malformed.
**② Why.** Downstream code (your app, the UI, other steps) needs reliable, machine-readable fields —
you can't parse free prose safely. Validation + retry guarantees the shape.
**③ Types & which to use.** Prompt-and-validate (portable) vs **native structured-output/function-
calling APIs** (the model is constrained to valid JSON — more reliable). **Use native structured
outputs** when your LLM supports them; fall back to validate-and-retry otherwise.

---

## 14. RAG vs CAG (Cache-Augmented Generation)

**① What it means.** Your PDF contrasts them. **RAG** retrieves relevant chunks per query. **CAG**
preloads the **entire knowledge base into the model's context once** ("Done Once") and skips
retrieval.
**② Why it matters.** CAG is simpler (no retrieval) and can be faster per query — **but only works
if the whole corpus fits in the context window**.
**③ Which to use.** **RAG** for us — our corpus (thousands of pages of filings) is **far too large**
for any context window, and it grows. **CAG** suits **small, fixed** knowledge bases (a single
policy doc, a product FAQ). We use RAG; CAG is good to understand but not applicable at 10k-user,
multi-filing scale.

---

# PART G — Measuring quality (the terms in your eval section)

## 15. Retrieval & generation metrics

**① What they mean.**
- **Recall@K** — of all the truly relevant chunks, what fraction showed up in your top K retrieved?
  (Did the right chunk make the shortlist at all?)
- **Precision@K** — of your top K retrieved, what fraction were actually relevant? (How clean is the
  shortlist?) Your PDF worked this example.
- **MRR (Mean Reciprocal Rank)** — how **high** was the first correct chunk ranked? (1st = 1.0,
  2nd = 0.5, 3rd = 0.33…). Rewards putting the right answer near the top.
- **Faithfulness** — is the generated answer **actually supported** by the retrieved chunks (no
  hallucination)? Usually judged by an LLM.
- **Answer relevance** — does the answer address the question asked?

**② Why we use them.**
They turn "is our RAG good?" from opinion into **numbers**, so every change (chunk size, model,
reranker) can be **proven** better or worse. Without metrics you're guessing.

**③ Which to use, when.**
- Tuning the **retriever** (chunking, embedding model, hybrid, rerank) → watch **Recall@K and MRR**.
- Tuning the **generation** (prompt, model, citations, "I don't know") → watch **faithfulness and
  answer relevance**.
- **Precision@K** helps show why hybrid fusion helps. Use the whole set together on the golden
  dataset, in CI.

---

## Quick-reference cheat sheet

| Term | One-line meaning | Our choice |
|---|---|---|
| Embedding | Text → numbers capturing meaning | Strong managed model, or BGE self-hosted |
| Vector search / ANN | Find nearest vectors fast | HNSW index |
| Distance metric | How closeness is scored | Cosine |
| Flat index | Check everything, exact | Baseline / tiny corpora |
| HNSW | Graph index, fast + accurate | **Default** |
| IVF | Cluster index for huge scale | Only at 10M+ vectors |
| TF-IDF | Old keyword scoring | Concept only |
| BM25 | Standard keyword scoring | **Yes**, the sparse half |
| Dense vs sparse | Meaning vs keywords | Use **both** |
| Hybrid retrieval | Run both, combine | **Yes** |
| RRF | Merge ranked lists by position | **Yes, k=60** |
| Reranking | Accurately re-score shortlist | Cross-encoder (Cohere → self-host) |
| Bi-encoder | Encodes separately, fast | = our embedder |
| Cross-encoder | Encodes jointly, accurate | = our reranker |
| pgvector | Vectors inside Postgres | Great simple first choice |
| Qdrant | Purpose-built vector DB | Great if we want a dedicated engine |
| Pinecone | Managed vector DB | If we want zero ops |
| Contextual retrieval | LLM adds situating sentence per chunk | **Yes** (+ prompt caching) |
| Structured outputs | Force valid JSON, validate, retry | **Yes** |
| RAG vs CAG | Retrieve per query vs preload all | **RAG** |
| Recall@K / MRR | Retriever quality | Tune retriever |
| Faithfulness | Answer grounded, no hallucination | Tune generation |

---

**Next:** once these concepts click, the three decisions in the design doc (cloud vs local,
depth vs speed, which companies) let us start Sprint 0. This file and `PRODUCTION_RAG_DESIGN.md`
are companions — the design doc is the *what/where*; this file is the *what-does-it-mean/why*.
