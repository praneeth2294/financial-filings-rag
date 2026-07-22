"""
text_clean.py — Stage 2 "Clean" from the design doc (BUILD_ARCHITECTURE §2.2).

The audit found this stage was never built, so page furniture was being embedded as if it
were content — e.g. every Apple chunk carried "Apple Inc. | 2023 Form 10-K | 47". Across
~11k chunks that is systematic noise in every vector.

What it does:
  1. BOILERPLATE REMOVAL — find lines that repeat across many pages of the SAME document and
     drop them. Detection normalizes digits (so "…10-K | 47" and "…10-K | 48" count as the
     same line) and only considers short lines, so real content is never removed.
  2. HYPHENATION REPAIR — join words split across line breaks ("informa-\ntion" -> "information").
  3. WHITESPACE NORMALIZATION — collapse runs of spaces, drop empty lines.

Deliberately conservative: financial statements are full of short numeric lines, so we never
drop a line just for being short — only for repeating like a header/footer.
"""

import re
from collections import Counter

from ingestion.parse.pdf_text import Page

# a line is only boilerplate-eligible if it's short (headers/footers are)
_MAX_BOILERPLATE_LEN = 100
# and it must appear on at least this fraction of the document's pages
_REPEAT_FRACTION = 0.25
# only bother on documents with enough pages for the statistic to mean anything
_MIN_PAGES = 8

_DIGITS = re.compile(r"\d+")
_WS = re.compile(r"[ \t]+")
_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")
_LETTERS = re.compile(r"[A-Za-z]")
# A line must contain at least this many letters to be boilerplate-eligible.
# CRITICAL: digit-normalization makes every numeric line look identical ("96,995" and
# "(565)" both become "#,#" / "(#)"), so without this guard the detector would classify
# the actual financial figures as repeated boilerplate and delete them.
_MIN_LETTERS = 3


def _norm_for_match(line: str) -> str:
    """Normalize a line for repeat-detection: lowercase, digits -> '#', collapse spaces."""
    return _WS.sub(" ", _DIGITS.sub("#", line.strip().lower()))


# Never strip these even though they repeat: they carry UNIT semantics, and losing them is
# how a financial system reports 13,931 without knowing it means $ millions.
_PROTECTED = ("million", "thousand", "billion", "per share", "except", "in usd", "$")

# A FORMATTED number (thousands separator or decimal) is a financial figure — 96,995 / 5.80.
# Such a line must never be deleted, even if it repeats. Bare integers (page numbers like
# "| 47") are NOT matched here, so real page furniture stays removable.
_FORMATTED_NUMBER = re.compile(r"\d[\d,]*[.,]\d")


def _eligible(line: str) -> bool:
    """Only word-bearing, short, non-unit, non-figure lines can be page furniture."""
    s = line.strip()
    if not s or len(s) > _MAX_BOILERPLATE_LEN:
        return False
    if len(_LETTERS.findall(s)) < _MIN_LETTERS:
        return False
    if _FORMATTED_NUMBER.search(s):       # carries a financial figure -> never boilerplate
        return False
    low = s.lower()
    return not any(p in low for p in _PROTECTED)


def find_boilerplate(pages: list[Page]) -> set[str]:
    """Normalized lines that repeat across enough pages to be page furniture."""
    if len(pages) < _MIN_PAGES:
        return set()
    counts: Counter[str] = Counter()
    for page in pages:
        # count each distinct line once per page
        seen = {_norm_for_match(ln) for ln in page.text.split("\n") if _eligible(ln)}
        counts.update(seen)
    threshold = max(2, int(len(pages) * _REPEAT_FRACTION))
    return {ln for ln, c in counts.items() if c >= threshold}


def clean_pages(pages: list[Page]) -> list[Page]:
    """Apply boilerplate removal + hyphenation repair + whitespace normalization."""
    boiler = find_boilerplate(pages)
    out: list[Page] = []
    for page in pages:
        # drop a line only if it is boilerplate-ELIGIBLE and matches a detected repeat,
        # so numeric/table lines are always preserved
        kept = [ln for ln in page.text.split("\n")
                if ln.strip() and not (_eligible(ln) and _norm_for_match(ln) in boiler)]
        text = "\n".join(kept)
        text = _HYPHEN_BREAK.sub(r"\1\2", text)   # rejoin hyphen-split words
        text = _WS.sub(" ", text)                  # collapse spaces/tabs
        text = text.strip()
        if not text:
            continue
        out.append(Page(pdf_page=page.pdf_page, printed_page=page.printed_page, text=text))
    return out
