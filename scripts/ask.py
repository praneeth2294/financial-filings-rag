"""
ask.py — ask the RAG system a question and get a grounded, cited answer.

Full pipeline: metadata filter -> hybrid (dense + BM25) -> RRF fusion -> cross-encoder
rerank -> top-K chunks -> self-hosted LLM with citation / "I don't know" / no-advice rules.

Usage:
  uv run python scripts/ask.py "What was Apple's net income in FY2023?"
  uv run python scripts/ask.py --show-context "Compare Microsoft and Alphabet revenue in FY2023"
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import TOP_K  # noqa: E402
from generation.answer import answer  # noqa: E402
from retrieval.query_filters import extract_filters  # noqa: E402
from retrieval.search import retrieve  # noqa: E402


def main() -> None:
    args = [a for a in sys.argv[1:] if a != "--show-context"]
    show_context = "--show-context" in sys.argv
    if not args:
        raise SystemExit('usage: uv run python scripts/ask.py "your question"')
    query = " ".join(args)

    print(f"\nQ: {query}")
    filters = extract_filters(query)
    print(f"   filters detected: {filters or 'none'}")

    t0 = time.time()
    chunks = retrieve(query, k=TOP_K)
    t_retrieve = time.time() - t0

    print(f"\n   retrieved {len(chunks)} chunks in {t_retrieve:.2f}s:")
    for i, c in enumerate(chunks, 1):
        page = c.get("printed_page") or c.get("pdf_page")
        preview = " ".join(c["text"].split())[:90]
        print(f"     {i}. [{c['doc_id']} p.{page}] {preview}...")
        if show_context:
            print("        " + " ".join(c["text"].split())[:600])

    t1 = time.time()
    result = answer(query, chunks)
    print(f"\nA ({time.time() - t1:.1f}s):\n{result['answer']}")
    print(f"\nSources: {', '.join(result['citations'])}")


if __name__ == "__main__":
    main()
