"""
run.py — Sprint 2 evaluation harness. THE SCOREBOARD.

Runs the golden dataset through the current retrieval pipeline and reports:
  - Retrieval (answer-in-context): Recall@1/3/5/10 and MRR for questions with a checkable
    answer string (table_lookup — the cleanest signal).
  - Doc-level recall for text_lookup (did we retrieve from the right document at all).
  - What is NOT scored yet, and why (honest reporting).

Every future change (BM25, reranking, different chunk size / embedding model) re-runs this
and we keep whatever moves the numbers up.

Usage:  uv run python eval/run.py
"""

import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import EMBED_MODEL, CHUNK_CHARS, CHUNKER, GOLDEN_FILE, DATA_DIR  # noqa: E402
from eval.metrics import first_hit_rank, recall_at_k, reciprocal_rank  # noqa: E402
from retrieval.search import retrieve  # noqa: E402

RETRIEVE_K = 10
KS = (1, 3, 5, 10)


def load_golden() -> list[dict]:
    return [json.loads(l) for l in GOLDEN_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]


def score_answer_in_context(rows: list[dict]) -> dict:
    """For table_lookup: is the gold number retrieved from the right doc?"""
    per_q, agg = [], defaultdict(float)
    for q in rows:
        chunks = retrieve(q["question"], k=RETRIEVE_K)
        rank = first_hit_rank(chunks, q["source_doc"], q["expected_answer"])
        per_q.append({"id": q["id"], "company": q["company"], "answer": q["expected_answer"],
                      "rank": rank})
        for k in KS:
            agg[f"recall@{k}"] += recall_at_k(rank, k)
        agg["mrr"] += reciprocal_rank(rank)
    n = len(rows)
    summary = {m: round(v / n, 3) for m, v in agg.items()}
    return {"n": n, "summary": summary, "per_question": per_q}


def score_doc_recall(rows: list[dict]) -> dict:
    """For text_lookup: did top-K include ANY chunk from the right document?"""
    hits = 0
    per_q = []
    for q in rows:
        chunks = retrieve(q["question"], k=RETRIEVE_K)
        got = any(c.get("doc_id") == q["source_doc"] for c in chunks)
        rank = next((i for i, c in enumerate(chunks, 1) if c.get("doc_id") == q["source_doc"]), None)
        hits += 1 if got else 0
        per_q.append({"id": q["id"], "doc": q["source_doc"], "doc_rank": rank})
    return {"n": len(rows), "doc_recall@10": round(hits / len(rows), 3), "per_question": per_q}


def main() -> None:
    golden = load_golden()
    table = [q for q in golden if q["type"] == "table_lookup"]
    text = [q for q in golden if q["type"] == "text_lookup" and q.get("source_doc")]

    print("=" * 68)
    print("RETRIEVAL EVALUATION  (dense-only)")
    print(f"  chunker         : {CHUNKER}")
    print(f"  embedding model : {EMBED_MODEL}")
    print(f"  chunk size      : {CHUNK_CHARS} chars")
    print(f"  retrieve top-K  : {RETRIEVE_K}")
    print("=" * 68)

    ans = score_answer_in_context(table)
    print(f"\n[A] Answer-in-context (table_lookup, n={ans['n']})")
    print("    " + "  ".join(f"{m}={v}" for m, v in ans["summary"].items()))
    print("    per question (rank of the chunk containing the gold number):")
    for r in ans["per_question"]:
        where = f"rank {r['rank']}" if r["rank"] else "NOT FOUND in top-10"
        print(f"      {r['id']} {r['company']:5} answer={r['answer']:>10}  ->  {where}")

    doc = score_doc_recall(text)
    print(f"\n[B] Doc-level recall (text_lookup, n={doc['n']})  doc_recall@10={doc['doc_recall@10']}")
    for r in doc["per_question"]:
        where = f"doc rank {r['doc_rank']}" if r["doc_rank"] else "right doc NOT retrieved"
        print(f"      {r['id']} {r['doc']:20} -> {where}")

    print("\n[C] Not scored by this harness yet (and why):")
    print("      multi_hop    : needs multi-doc / query decomposition (later)")
    print("      chart_image  : answers partly visual / approximate (no clean string)")
    print("      unanswerable : tests generation REFUSAL, not retrieval (Sprint 5)")

    # persist a timestamped result so we can track improvement over sprints
    out = DATA_DIR / "eval" / f"eval_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps({
        "config": {"chunker": CHUNKER, "embed_model": EMBED_MODEL,
                   "chunk_chars": CHUNK_CHARS, "k": RETRIEVE_K},
        "answer_in_context": ans, "doc_recall": doc,
    }, indent=2), encoding="utf-8")
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
