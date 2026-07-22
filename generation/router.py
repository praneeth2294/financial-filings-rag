"""
router.py — decide whether a question should be answered from the FILINGS or from the
model's own general knowledge.

Why this is delicate. The system's core guarantee is "answers come only from the filings,
otherwise I don't know". Letting the model answer from its own knowledge weakens that — so the
router is deliberately ASYMMETRIC:

    financial / company / uncertain  ->  RAG   (grounded, cited, refuses when unsupported)
    clearly general or chit-chat     ->  GENERAL (model knowledge, explicitly labelled)

The dangerous error is a FINANCIAL question routed to GENERAL — that produces an authoritative
looking number with no source, which is exactly the failure this project exists to prevent.
A general question routed to RAG is harmless (it just says "I don't know").
So: default to RAG, and route to GENERAL only on positive evidence that it is safe.

General answers are prefixed so a reader can never mistake them for filing-sourced facts, and
the LLM is told not to state financial figures in that mode.
"""

import re

from retrieval.query_filters import COMPANY_ALIASES

RAG = "rag"
GENERAL = "general"
SYSTEM = "system"      # answered deterministically by the server (e.g. today's date)
CONVERSATION = "conversation"   # about THIS chat ("what did I ask first?")

GENERAL_DISCLAIMER = "(General knowledge — not from the filings.)"

# Hardened against fabrication. Observed failure: asked about the "Cockroach Janata Party"
# (a party that does not exist) the model confidently replied that it "was founded by former
# BJP leader Lal Krishna Advani" — inventing a specific fact and attaching a real person's
# name. General mode has NO grounding, so admitting ignorance must be made the easy path.
GENERAL_SYSTEM = (
    "You are a helpful assistant answering a general-knowledge question.\n"
    "RULES:\n"
    "1. If you are not confident the thing being asked about is REAL and you actually know it, "
    "reply exactly: \"I'm not sure about that, and I'd rather not guess.\" "
    "Do NOT invent people, organisations, dates or events.\n"
    "2. Never invent a founder, leader, author or origin for something you do not recognise. "
    "If the subject sounds unfamiliar or made-up, say you don't recognise it.\n"
    "3. Do NOT state any company financial figures, revenues, earnings or stock information — "
    "those must be looked up in the filings.\n"
    "4. Never give investment advice.\n"
    "5. Say plainly when something may be out of date (your knowledge has a cutoff).\n"
    "6. Keep it to one or two sentences.\n"
    "\n"
    "Examples:\n"
    "Q: What is 2+2?\nA: 2 + 2 equals 4.\n"
    "Q: Who is the Zorblatt Freedom Alliance founded by?\n"
    "A: I'm not sure about that, and I'd rather not guess."
)

# Anything financial/corporate keeps the grounded path.
_FINANCIAL_TERMS = (
    "revenue", "income", "profit", "loss", "margin", "earnings", "eps", "ebitda",
    "cash", "assets", "liabilit", "equity", "expense", "cost", "r&d", "research and development",
    "segment", "filing", "10-k", "10k", "annual report", "balance sheet", "fiscal",
    "shareholder", "stockholder", "dividend", "buyback", "repurchase", "risk factor",
    "guidance", "outlook", "quarter", "capex", "depreciation", "tax", "goodwill",
    "employee", "headcount", "competition", "supply chain", "legal proceeding",
)

# Clearly-general intents we are comfortable answering without grounding.
_GENERAL_PATTERNS = [
    r"^\s*(hi|hello|hey|thanks|thank you|good (morning|afternoon|evening))\b",
    r"^\s*what (are|can) you (do|help)\b",
    r"^\s*who are you\b",
    r"\bwhat is\s+[-+*/0-9\s().]+\?*\s*$",          # "what is 2+2"
    r"^\s*[-+*/0-9\s().]+\s*=?\s*\?*\s*$",           # bare arithmetic
    # "who is <person>" — general knowledge, unless a company/financial term appears
    # (checked first in route()), so "who is the CEO of Apple?" still goes to RAG.
    r"^\s*who (is|was|are|were)\b",
    r"\bwhat does (rag|llm|ai|api) stand for\b",
    r"\bexplain\b.*\b(concept|term|meaning) of\b",
    r"^\s*(what|where) is the (capital|population|currency|language)\b",
    r"^\s*how (do|does) (you|i|one)\b",
    r"^\s*(define|meaning of)\b",
]
_GENERAL_RE = [re.compile(p, re.IGNORECASE) for p in _GENERAL_PATTERNS]

_ARITHMETIC = re.compile(r"^[\s\d+\-*/().]+$")

# Arithmetic written in words: "what is the value if we multiply 100 with 56?"
# Symbol-only detection missed these and sent them to the filings.
_WORD_MATH = re.compile(
    r"\b(multiply|multiplied|times|divide|divided|plus|minus|add|added|subtract|"
    r"sum|product|square root|percent of)\b.*\d|"
    r"\d.*\b(multiply|multiplied|times|divide|divided|plus|minus|add|added|subtract|"
    r"sum|product|percent of)\b",
    re.IGNORECASE)

# Questions about THIS conversation. These must be answered from the session history —
# routing them to the filings produced a random Meta sentence as "your first question".
_CONVERSATION_PATTERNS = [
    r"\b(my|our|the)\s+(first|last|previous|earlier|initial)\s+(question|message|query)\b",
    r"\bwhat (did|have) (i|we) (ask|say|said)\b",
    r"\b(summari[sz]e|recap)\b.*\b(conversation|chat|session|we (talked|discussed))\b",
    r"\bwhat (was|were) (my|our) .*(question|ask)",
    r"\bdo you remember\b.*\b(ask|question|say)",
    r"\bwhat have we (talked|discussed)\b",
]
_CONVERSATION_RE = [re.compile(p, re.IGNORECASE) for p in _CONVERSATION_PATTERNS]


def is_about_conversation(question: str) -> bool:
    return any(r.search(question) for r in _CONVERSATION_RE)

# Questions about "now" that neither the filings nor a frozen model can answer correctly.
# The FILINGS failure was real: asked "what is today's date?", retrieval returned a filing and
# the model reported a date printed inside it ("October 2, 2015") as today's date. A frozen LLM
# would be equally wrong — it has a training cutoff, not a clock. The SERVER does have a clock,
# so we answer these deterministically instead of letting either component guess.
_DATETIME_PATTERNS = [
    r"\b(today'?s?|current|todays)\s+(date|day|time|year|month)\b",
    r"^\s*what('?s| is)\s+(the\s+)?(date|time|day|year|month)\b",
    r"\bwhat (day|date|time|year|month) is it\b",
    r"\bwhat is today\b",
    r"\btime is it\b",
]
_DATETIME_RE = [re.compile(p, re.IGNORECASE) for p in _DATETIME_PATTERNS]


def system_answer(question: str) -> str | None:
    """Deterministic answers for things the server knows better than any model."""
    if any(r.search(question) for r in _DATETIME_RE):
        from datetime import datetime
        now = datetime.now().astimezone()
        return (f"Today is {now:%A, %d %B %Y} (server time {now:%H:%M %Z}). "
                f"Note: this is the server clock, not information from the filings.")
    return None


def mentions_company(question: str) -> bool:
    low = question.lower()
    return any(a in low for aliases in COMPANY_ALIASES.values() for a in aliases)


def mentions_financial_term(question: str) -> bool:
    low = question.lower()
    return any(t in low for t in _FINANCIAL_TERMS)


def route(question: str) -> str:
    """Return SYSTEM, RAG or GENERAL. Biased toward RAG — see the module docstring."""
    q = question.strip()
    if not q:
        return RAG

    # Questions about this chat are answered from the session history, not the filings.
    if is_about_conversation(q):
        return CONVERSATION

    # Date/time is answered from the server clock — never from filings or model memory.
    if any(r.search(q) for r in _DATETIME_RE):
        return SYSTEM

    # Arithmetic in words ("multiply 100 with 56") is general, not a filings question.
    if _WORD_MATH.search(q) and not mentions_company(q):
        return GENERAL

    # Any hint of company/financial content -> grounded path, no exceptions.
    if mentions_company(q) or mentions_financial_term(q):
        return RAG

    # Pure arithmetic is unambiguously safe.
    if _ARITHMETIC.match(q.replace("?", "").strip()):
        return GENERAL

    if any(r.search(q) for r in _GENERAL_RE):
        return GENERAL

    # Unknown intent -> grounded path (worst case: an honest "I don't know").
    return RAG
