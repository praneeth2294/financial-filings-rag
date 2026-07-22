"""
meta.py — answer questions ABOUT this conversation, from the stored session history.

Observed failure: asked "what was my first question?", the router sent it to RAG, retrieval
searched 11,212 filing chunks, and the model reported a random Meta sentence as the user's
first question. The system HAD the history — it just never used it for anything except
rewriting follow-ups.

These answers are built in code from the session log, so they cannot be hallucinated.
"""

import re

from conversation.store import history

_FIRST = re.compile(r"\b(first|initial|1st)\b", re.IGNORECASE)
_LAST = re.compile(r"\b(last|previous|latest|most recent)\b", re.IGNORECASE)
_SUMMARY = re.compile(r"\b(summari[sz]e|recap|what have we|all my|list)\b", re.IGNORECASE)


def answer_about_conversation(question: str, session_id: str | None) -> str:
    """Answer from the session log. Never guesses — if there is no history, it says so."""
    if not session_id:
        return ("I don't have a conversation history for this request — no session was "
                "provided, so I can't tell what you asked earlier.")

    # A large window: this is a lookup over the log, not context for a prompt.
    turns = history(session_id, limit=200)
    # The meta-question itself may already be stored; ignore it when reporting.
    turns = [t for t in turns if not _is_meta(t["question"])]

    if not turns:
        return "This is the start of our conversation — you haven't asked anything else yet."

    if _SUMMARY.search(question):
        lines = [f"{i}. {t['question']}" for i, t in enumerate(turns, 1)]
        return "Here is what you have asked in this conversation:\n" + "\n".join(lines)

    if _LAST.search(question):
        t = turns[-1]
        return f'Your previous question was: "{t["question"]}"'

    if _FIRST.search(question):
        t = turns[0]
        return f'Your first question in this conversation was: "{t["question"]}"'

    # Fallback: show the whole log rather than guess which turn was meant.
    lines = [f"{i}. {t['question']}" for i, t in enumerate(turns, 1)]
    return ("Here is what you have asked in this conversation:\n" + "\n".join(lines))


def _is_meta(question: str) -> bool:
    from generation.router import is_about_conversation
    return is_about_conversation(question)
