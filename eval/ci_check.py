"""
ci_check.py — eval as a REGRESSION GATE (design §5.1: "run in CI").

Runs the retrieval scoreboard and exits non-zero if quality drops below the thresholds we
have already achieved. This is what turns "we measured it once" into "it cannot silently get
worse" — the failure mode that nearly bit us twice in this project (structured chunking and
the Clean stage both looked like improvements and were not).

Thresholds are set slightly BELOW current measured values so normal reranker jitter doesn't
fail the build, but a real regression does.

Usage:  uv run python eval/ci_check.py            # gate on defaults
        uv run python eval/ci_check.py --update   # record current scores as the new baseline
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import DATA_DIR  # noqa: E402
from eval.run import load_golden, score_answer_in_context, score_doc_recall  # noqa: E402

BASELINE_FILE = DATA_DIR / "eval" / "baseline.json"

# Floors: current measured is recall@5=1.0, recall@10=1.0, mrr~0.77-0.85, doc_recall=1.0
DEFAULT_THRESHOLDS = {
    "recall@5": 0.85,
    "recall@10": 0.95,
    "mrr": 0.65,
    "doc_recall@10": 0.90,
}


def measure() -> dict:
    golden = load_golden()
    table = [q for q in golden if q["type"] == "table_lookup"]
    text = [q for q in golden if q["type"] == "text_lookup" and q.get("source_doc")]
    ans = score_answer_in_context(table)
    doc = score_doc_recall(text)
    return {**ans["summary"], "doc_recall@10": doc["doc_recall@10"]}


def thresholds() -> dict:
    if BASELINE_FILE.exists():
        saved = json.loads(BASELINE_FILE.read_text(encoding="utf-8"))
        return saved.get("thresholds", DEFAULT_THRESHOLDS)
    return DEFAULT_THRESHOLDS


def main() -> None:
    scores = measure()
    if "--update" in sys.argv:
        BASELINE_FILE.parent.mkdir(parents=True, exist_ok=True)
        BASELINE_FILE.write_text(json.dumps(
            {"scores": scores, "thresholds": DEFAULT_THRESHOLDS}, indent=2), encoding="utf-8")
        print(f"baseline updated -> {BASELINE_FILE}\n{json.dumps(scores, indent=2)}")
        return

    limits = thresholds()
    print("RETRIEVAL REGRESSION GATE")
    failures = []
    for metric, floor in limits.items():
        got = scores.get(metric)
        ok = got is not None and got >= floor
        print(f"  {metric:15} {got}   (floor {floor})  {'PASS' if ok else 'FAIL'}")
        if not ok:
            failures.append(f"{metric}={got} < {floor}")

    if failures:
        print("\nREGRESSION DETECTED:\n  " + "\n  ".join(failures))
        sys.exit(1)
    print("\nAll retrieval metrics within tolerance.")


if __name__ == "__main__":
    main()
