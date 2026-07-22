"""
feedback.py — user feedback capture (design §2.9 / §7 item 17).

The design calls for a flywheel: thumbs-down answers are reviewed and converted into golden
dataset cases, so the eval set grows from real failures instead of our imagination.

The warning in the design doc was explicit — "thumbs-down must be REVIEWED and converted into
golden cases, or you collect data no one uses." So this module does two things:
  1. stores the feedback linked to its trace_id (so we can see exactly what was retrieved)
  2. exports thumbs-down items in GOLDEN DATASET SHAPE, ready for human verification

The export is deliberately marked `verification_status: "unverified"` — a real answer must
still be confirmed against the filing by a human before it can grade the system.
"""

import json
import threading
from datetime import datetime, timezone
from pathlib import Path

from config import DATA_DIR

FEEDBACK_FILE = DATA_DIR / "feedback.jsonl"
_lock = threading.Lock()


def record(trace_id: str, question: str, answer: str, rating: str,
           comment: str | None = None) -> dict:
    """Store one feedback item. rating is 'up' or 'down'."""
    item = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "trace_id": trace_id,
        "question": question,
        "answer": answer,
        "rating": rating,
        "comment": comment,
    }
    FEEDBACK_FILE.parent.mkdir(parents=True, exist_ok=True)
    with _lock, FEEDBACK_FILE.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    return item


def load() -> list[dict]:
    if not FEEDBACK_FILE.exists():
        return []
    return [json.loads(l) for l in FEEDBACK_FILE.read_text(encoding="utf-8").splitlines()
            if l.strip()]


def stats() -> dict:
    items = load()
    up = sum(1 for i in items if i["rating"] == "up")
    down = sum(1 for i in items if i["rating"] == "down")
    total = up + down
    return {"total": total, "up": up, "down": down,
            "satisfaction": round(up / total, 3) if total else None}


def export_candidates(out_path: Path | None = None) -> Path:
    """Write thumbs-down questions as candidate golden cases (needing human verification)."""
    out_path = out_path or (DATA_DIR / "golden" / "candidates_from_feedback.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    downs = [i for i in load() if i["rating"] == "down"]
    with out_path.open("w", encoding="utf-8") as fh:
        for i, item in enumerate(downs, 1):
            fh.write(json.dumps({
                "id": f"fb{i:03d}",
                "question": item["question"],
                "type": "TODO: classify (table_lookup/text_lookup/multi_hop/...)",
                "expected_answer": "TODO: verify against the filing by hand",
                "source_doc": None,
                "source_page": None,
                "must_refuse": False,
                "verification_status": "unverified",
                "notes": f"from user feedback {item['ts']}; model said: {item['answer'][:160]}",
            }, ensure_ascii=False) + "\n")
    return out_path
