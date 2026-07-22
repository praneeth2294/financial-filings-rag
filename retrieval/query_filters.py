"""
query_filters.py — extract metadata filters from the question (design §4, step 3).

"What was Alphabet's R&D expense in FY2023?" -> {company: GOOGL, fiscal_year: 2023}

Why this matters more than it looks: our corpus is 5 companies x 5 years of very similar
documents. Without a filter, a question about Alphabet's R&D competes against Apple's, Meta's
and NVIDIA's R&D chunks, which all look nearly identical to an embedding model. Filtering to
the right filing removes that cross-document noise before ranking even starts.

It also makes us robust to the Clean stage stripping repeated company-name headers: document
identity now comes from PAYLOAD METADATA, not from hoping the name survives in the chunk text.
"""

import re

# ticker -> spellings that might appear in a question
COMPANY_ALIASES = {
    "AAPL": ("apple",),
    "MSFT": ("microsoft", "msft"),
    "GOOGL": ("alphabet", "google", "googl"),
    "NVDA": ("nvidia", "nvda"),
    "META": ("meta", "facebook"),
}

_FY = re.compile(r"\bFY\s?(\d{4})\b", re.IGNORECASE)
_YEAR = re.compile(r"\b(20[0-9]{2})\b")


def extract_company(query: str) -> str | None:
    low = query.lower()
    for ticker, aliases in COMPANY_ALIASES.items():
        if any(a in low for a in aliases):
            return ticker
    return None


def extract_fiscal_year(query: str) -> int | None:
    m = _FY.search(query) or _YEAR.search(query)
    return int(m.group(1)) if m else None


def extract_filters(query: str) -> dict:
    """Return only the filters we could confidently detect (may be empty)."""
    out = {}
    company = extract_company(query)
    year = extract_fiscal_year(query)
    if company:
        out["company"] = company
    if year:
        out["fiscal_year"] = year
    return out
