"""
rewrite.py — turn a follow-up into a standalone question.

THE KEY INSIGHT: you cannot fix follow-ups by pasting history into the generation prompt,
because RETRIEVAL breaks first. "What about 2022?" embeds to nothing useful, gives BM25 no
terms, and yields a metadata filter with a year but no company. The question must be rewritten
BEFORE the search runs.

    Turn 1  "What was Apple's net income in FY2023?"  -> {AAPL, 2023} -> $96,995M
    Turn 2  "What about 2022?"
            -> rewritten: "What was Apple's net income in FY2022?"
            -> {AAPL, 2022} -> correct answer

We only rewrite when the question LOOKS dependent (pronouns, "what about", no company named).
Rewriting everything would waste an LLM call per turn and can corrupt already-standalone
questions — a real failure mode where "What was Microsoft's revenue?" becomes an Apple question
because Apple was discussed earlier.
"""

import logging
import re

from conversation.store import history
from retrieval.query_filters import extract_company

log = logging.getLogger(__name__)

# Phrasings that cannot stand alone.
_DEPENDENT_PATTERNS = [
    r"^\s*(and|what|how)\s+about\b",
    r"\b(it|its|it's|they|their|them|that|those|this|these)\b",
    r"^\s*(and|but|also|then)\b",
    r"\b(same|similar)\s+(for|question)\b",
    r"^\s*(what|how)\s+about\b",
    r"^\s*(why|how)\s*\?*\s*$",
]
_DEPENDENT_RE = [re.compile(p, re.IGNORECASE) for p in _DEPENDENT_PATTERNS]

# A bare year/quarter with no other content, e.g. "2022?" or "FY2022"
_BARE_PERIOD = re.compile(r"^\s*(fy)?\s*(19|20)\d{2}\s*\??\s*$", re.IGNORECASE)

REWRITE_SYSTEM = (
    "You rewrite follow-up questions so they can be understood on their own.\n"
    "Use the conversation history to fill in what the follow-up leaves implicit "
    "(company, fiscal year, metric).\n"
    "Output ONLY the rewritten question — no explanation, no quotes.\n"
    "If the question is already self-contained, output it unchanged."
)


def looks_dependent(question: str) -> bool:
    """True if the question probably needs conversation context to make sense.

    Deliberately requires an EXPLICIT dependency signal (a pronoun, "what about", or a bare
    period). An earlier version also treated "short question with no company named" as
    dependent — that misfired on plainly standalone questions like "what is 2+2?" and
    "what is the current date?", wasting an LLM call and mislabelling them as follow-ups.
    """
    q = question.strip()
    if _BARE_PERIOD.match(q):
        return True
    return any(r.search(q) for r in _DEPENDENT_RE)


def _format_history(turns: list[dict]) -> str:
    return "\n".join(f"User: {t['question']}\nAssistant: {t['answer']}" for t in turns)


def rewrite_if_needed(question: str, session_id: str | None) -> tuple[str, bool]:
    """Return (question_to_use, was_rewritten)."""
    if not session_id:
        return question, False

    # Only grounded (RAG) questions need conversation context. Rewriting a date/time or
    # general-knowledge question wastes an LLM call and can corrupt it — e.g. "what time is
    # it" trips the pronoun rule on "it" without referring to anything said earlier.
    from generation.router import RAG, route
    if route(question) != RAG:
        return question, False

    if not looks_dependent(question):
        return question, False

    turns = history(session_id)
    if not turns:
        return question, False

    try:
        from generation.llm import generate
        user = (f"Conversation so far:\n{_format_history(turns)}\n\n"
                f"Follow-up question: {question}\n\nRewritten standalone question:")
        rewritten = generate(REWRITE_SYSTEM, user, max_new_tokens=60).strip()
        rewritten = rewritten.strip('"').split("\n")[0].strip()
        # Guard against a degenerate rewrite (empty, or absurdly long)
        if not rewritten or len(rewritten) > 300:
            return question, False
        log.info("rewrote follow-up: %r -> %r", question, rewritten)
        return rewritten, True
    except Exception as exc:
        log.warning("rewrite failed (%s) — using the original question", exc)
        return question, False
