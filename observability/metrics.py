"""
metrics.py — aggregate metrics computed from the request traces we already write.

The traces in observability/trace.py record per-stage latency and token usage for every
request. Aggregating them gives the numbers you actually quote about a service — p50/p95
latency, tokens per answer, cache hit rate, mode mix — without adding a tracing service.

That is the point: a dashboard (Langfuse, OTel) changes where these numbers are *displayed*,
not whether they exist. The instrumentation is the hard part and it is already done, so this
stays useful and swapping the sink later is a small change.

Caveat, stated plainly: these are measured from whatever traffic has actually run — mostly
development queries on one machine. They are NOT load-test results. Concurrency has not been
measured; see ROADMAP.md.
"""

import json
from collections import Counter
from pathlib import Path

from config import DATA_DIR

TRACE_DIR = DATA_DIR / "traces"


def _percentile(values: list[float], pct: float) -> float | None:
    """Nearest-rank percentile. No numpy dependency needed for a sorted list."""
    if not values:
        return None
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, round(pct / 100 * len(ordered) + 0.5) - 1))
    return round(ordered[idx], 3)


def load_traces(days: int | None = None) -> list[dict]:
    """Read trace files (all, or the most recent `days` files)."""
    if not TRACE_DIR.exists():
        return []
    files = sorted(TRACE_DIR.glob("traces_*.jsonl"))
    if days:
        files = files[-days:]
    out = []
    for f in files:
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return out


def summarize(traces: list[dict] | None = None) -> dict:
    """Aggregate latency, token usage and routing mix across requests."""
    traces = load_traces() if traces is None else traces
    if not traces:
        return {"requests": 0,
                "note": "no traces yet — ask some questions via the API first"}

    def series(key: str) -> list[float]:
        return [t["timings"][key] for t in traces
                if isinstance(t.get("timings"), dict) and isinstance(
                    t["timings"].get(key), (int, float))]

    total = series("total_s")
    retrieval = series("retrieval_s")
    generation = series("generation_s")

    prompt_toks = [t["usage"]["prompt_tokens"] for t in traces
                   if isinstance(t.get("usage"), dict) and t["usage"].get("prompt_tokens")]
    completion_toks = [t["usage"]["completion_tokens"] for t in traces
                       if isinstance(t.get("usage"), dict)
                       and t["usage"].get("completion_tokens")]

    cached = sum(1 for t in traces if t.get("cached"))
    refused = Counter(t["refused"] for t in traces if t.get("refused"))
    modes = Counter(t.get("mode", "unknown") for t in traces)

    return {
        "requests": len(traces),
        "latency_s": {
            "total": {"p50": _percentile(total, 50), "p95": _percentile(total, 95),
                      "p99": _percentile(total, 99),
                      "max": round(max(total), 3) if total else None},
            "retrieval": {"p50": _percentile(retrieval, 50), "p95": _percentile(retrieval, 95)},
            "generation": {"p50": _percentile(generation, 50),
                           "p95": _percentile(generation, 95)},
        },
        "tokens": {
            "prompt": {"p50": _percentile(prompt_toks, 50), "p95": _percentile(prompt_toks, 95),
                       "total": sum(prompt_toks)},
            "completion": {"p50": _percentile(completion_toks, 50),
                           "p95": _percentile(completion_toks, 95),
                           "total": sum(completion_toks)},
            "per_answer_p50": _percentile(
                [p + c for p, c in zip(prompt_toks, completion_toks)], 50),
        },
        "cache_hit_rate": round(cached / len(traces), 3),
        "modes": dict(modes),
        "refusals": dict(refused),
        "caveat": "measured from development traffic on one machine; not a load test",
    }


def format_report(summary: dict) -> str:
    if not summary.get("requests"):
        return summary.get("note", "no data")
    lat, tok = summary["latency_s"], summary["tokens"]
    lines = [
        f"requests analysed : {summary['requests']}",
        "",
        "latency (seconds)",
        f"  total       p50 {lat['total']['p50']}   p95 {lat['total']['p95']}   "
        f"p99 {lat['total']['p99']}   max {lat['total']['max']}",
        f"  retrieval   p50 {lat['retrieval']['p50']}   p95 {lat['retrieval']['p95']}",
        f"  generation  p50 {lat['generation']['p50']}   p95 {lat['generation']['p95']}",
        "",
        "tokens",
        f"  prompt      p50 {tok['prompt']['p50']}   p95 {tok['prompt']['p95']}",
        f"  completion  p50 {tok['completion']['p50']}   p95 {tok['completion']['p95']}",
        f"  per answer  p50 {tok['per_answer_p50']}",
        "",
        f"cache hit rate    : {summary['cache_hit_rate']}",
        f"routing mix       : {summary['modes']}",
        f"refusals          : {summary['refusals'] or 'none'}",
        "",
        f"NOTE: {summary['caveat']}",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    import sys
    from pathlib import Path as _P
    sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
    print(format_report(summarize()))
