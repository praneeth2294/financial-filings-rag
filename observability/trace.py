"""
trace.py — per-request tracing (design §2.9).

"Every request emits a trace: rewritten query, filters, retrieved chunks, fused order,
reranked top-K, final prompt, answer, tokens, cost, per-stage latency."

Without this, a production RAG is a black box: when a user reports a bad answer you cannot
tell whether retrieval missed the evidence, the reranker buried it, or the model ignored it.
Each trace records enough to answer that question.

Storage is JSONL on disk — appropriate at this scale and trivially greppable. In a larger
deployment this becomes Langfuse/OpenTelemetry (same fields, different sink).
"""

import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from config import DATA_DIR

TRACE_DIR = DATA_DIR / "traces"
_lock = threading.Lock()


def new_trace_id() -> str:
    return uuid.uuid4().hex[:16]


def _today_file() -> Path:
    TRACE_DIR.mkdir(parents=True, exist_ok=True)
    return TRACE_DIR / f"traces_{datetime.now(timezone.utc):%Y%m%d}.jsonl"


def record(trace: dict) -> None:
    """Append one request trace. Never raises — observability must not break serving."""
    try:
        trace.setdefault("ts", datetime.now(timezone.utc).isoformat(timespec="seconds"))
        with _lock, _today_file().open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(trace, ensure_ascii=False) + "\n")
    except Exception:  # noqa: BLE001 - deliberately swallowed
        pass


def build(trace_id: str, question: str, *, filters: dict, chunks: list[dict],
          answer: str, timings: dict, cached: bool, refused: str | None,
          injection_incidents: list, top_k: int) -> dict:
    """Assemble the trace payload from a completed request."""
    return {
        "trace_id": trace_id,
        "question": question,
        "filters": filters,
        "cached": cached,
        "refused": refused,
        "injection_incidents": injection_incidents,
        "top_k": top_k,
        # what retrieval actually surfaced, in order — the key debugging signal
        "retrieved": [
            {"rank": i + 1,
             "doc_id": c.get("doc_id"),
             "printed_page": c.get("printed_page"),
             "pdf_page": c.get("pdf_page"),
             "score": round(c.get("score", 0.0), 4),
             "rerank_score": round(c["rerank_score"], 4) if "rerank_score" in c else None,
             "preview": " ".join(c.get("text", "").split())[:160]}
            for i, c in enumerate(chunks)
        ],
        "answer": answer,
        "timings": timings,
    }


def read_recent(limit: int = 20) -> list[dict]:
    """Most recent traces (newest first) for the /api/traces endpoint."""
    path = _today_file()
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()[-limit:]
    out = []
    for ln in reversed(lines):
        try:
            out.append(json.loads(ln))
        except json.JSONDecodeError:
            continue
    return out
