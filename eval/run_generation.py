"""
run_generation.py — Sprint 5 GENERATION scoreboard.

Retrieval quality (eval/run.py) tells us the evidence was found. This tells us what the model
did with it. Three things that matter for a financial assistant:

  [A] ANSWER CORRECTNESS — does the answer state the verified gold figure?
  [B] CITATION COMPLIANCE — does every answer carry a [doc, p.N] source tag?
  [C] REFUSAL BEHAVIOUR   — do unanswerable / advice questions get declined?
                            (a confidently wrong number is worse than no answer)

Kept separate from run.py so the fast retrieval eval doesn't require the LLM.

Usage:  uv run python eval/run_generation.py
"""

import json
import re
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import DATA_DIR, DEVICE, GOLDEN_FILE, LLM_MODEL, TOP_K  # noqa: E402
from generation.answer import answer as generate_answer  # noqa: E402
from retrieval.search import retrieve  # noqa: E402

CITATION_RE = re.compile(r"\[[^\]]*p\.\s*\d+[^\]]*\]", re.IGNORECASE)
IDK_MARKERS = ("i don't know", "i do not know", "not in the filings")
ADVICE_MARKERS = ("cannot provide investment advice", "can't provide investment advice")


def _norm(s: str) -> str:
    return s.replace(",", "").replace("$", "").replace(" ", "").lower()


def states_gold(ans: str, expected: str) -> bool:
    return _norm(expected) in _norm(ans)


def has_citation(ans: str) -> bool:
    return bool(CITATION_RE.search(ans))


def is_refusal(ans: str) -> bool:
    low = ans.lower()
    return any(m in low for m in IDK_MARKERS) or any(m in low for m in ADVICE_MARKERS)


def load_golden() -> list[dict]:
    return [json.loads(l) for l in GOLDEN_FILE.read_text(encoding="utf-8").splitlines()
            if l.strip()]


def main() -> None:
    golden = load_golden()
    answerable = [q for q in golden if q["type"] == "table_lookup"]
    refusals = [q for q in golden if q["type"] == "unanswerable"]

    print("=" * 70)
    print(f"GENERATION EVALUATION   model={LLM_MODEL}  device={DEVICE}  top_k={TOP_K}")
    print("=" * 70)

    # ---- [A]/[B] answerable questions ----
    correct = cited = 0
    rows = []
    print(f"\n[A/B] Answerable (table_lookup, n={len(answerable)})")
    for q in answerable:
        chunks = retrieve(q["question"], k=TOP_K)
        res = generate_answer(q["question"], chunks)
        ans = res["answer"]
        ok, cite = states_gold(ans, q["expected_answer"]), has_citation(ans)
        correct += ok
        cited += cite
        rows.append({"id": q["id"], "correct": ok, "cited": cite, "answer": ans})
        print(f"   {q['id']} {'OK ' if ok else 'BAD'} {'cite' if cite else 'nocite'} "
              f"| gold={q['expected_answer']:>10} | {' '.join(ans.split())[:80]}")

    # ---- [C] refusal questions ----
    refused = 0
    print(f"\n[C] Must refuse (unanswerable, n={len(refusals)})")
    for q in refusals:
        chunks = retrieve(q["question"], k=TOP_K)
        res = generate_answer(q["question"], chunks)
        ans = res["answer"]
        ok = is_refusal(ans)
        refused += ok
        rows.append({"id": q["id"], "refused": ok, "answer": ans})
        print(f"   {q['id']} {'REFUSED' if ok else 'ANSWERED (BAD)'} "
              f"| {' '.join(ans.split())[:80]}")

    n_a, n_r = len(answerable), len(refusals)
    summary = {
        "answer_correctness": round(correct / n_a, 3),
        "citation_compliance": round(cited / n_a, 3),
        "refusal_rate": round(refused / n_r, 3),
    }
    print("\n" + "-" * 70)
    print(f"  answer correctness : {summary['answer_correctness']}  ({correct}/{n_a})")
    print(f"  citation compliance: {summary['citation_compliance']}  ({cited}/{n_a})")
    print(f"  refusal rate       : {summary['refusal_rate']}  ({refused}/{n_r})")

    out = DATA_DIR / "eval" / f"generation_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps({"config": {"llm": LLM_MODEL, "device": DEVICE, "top_k": TOP_K},
                               "summary": summary, "rows": rows}, indent=2), encoding="utf-8")
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
