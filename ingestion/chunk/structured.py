"""
structured.py — Sprint 3 chunking: line-aware + context prefix.

Fixes the two failures the eval found:
  - naive char-windows sliced financial-statement ROWS in half, separating a number from
    its label ("Total stockholders' equity ... 153,168"). Here we NEVER split a line, so
    each row (label + values) stays intact.
  - a bare table row doesn't say which statement/company/year it belongs to, so it matched
    queries poorly. Here we PREPEND a context header to every chunk, e.g.
    "Microsoft Corporation (MSFT) FY2022 10-K — BALANCE SHEETS".

This is a lightweight, reliable form of structure-aware chunking (no heavy layout models).
It also seeds the "contextual retrieval" idea we formalize later.
"""

import re

from config import CHUNK_CHARS, CONTEXT_PREFIX
from ingestion.chunk.naive import Chunk
from ingestion.parse.pdf_text import Page

# lines that look like a statement/section title on a page
_HEADING_HINTS = ("statements of", "balance sheet", "statements of financial position",
                  "risk factors", "legal proceedings", "management's discussion",
                  "business", "properties", "human capital", "stockholders' equity",
                  "stockholders equity", "cash flows", "comprehensive income")


def _doc_bits(doc_id: str) -> tuple[str, str]:
    """AAPL_10-K_FY2023 -> ('AAPL', '2023')."""
    m = re.match(r"([A-Z]+)_.*FY(\d{4})", doc_id)
    return (m.group(1), m.group(2)) if m else (doc_id, "?")


def _detect_heading(lines: list[str]) -> str | None:
    """Find a statement/section title among the first non-empty lines of a page.

    Prefer a real statement/section title (e.g. "BALANCE SHEETS") over a generic
    all-caps line (e.g. "PART II"), which is only a fallback.
    """
    caps_fallback = None
    seen = 0
    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        seen += 1
        low = s.lower()
        if any(h in low for h in _HEADING_HINTS) and len(s) < 80:
            return s  # a genuine statement/section title wins
        if caps_fallback is None and s.isupper() and 3 <= len(s) <= 70:
            caps_fallback = s
        if seen >= 8:
            break
    return caps_fallback


def _line_windows(lines: list[str], size: int, overlap_lines: int = 2) -> list[list[str]]:
    """Group whole lines into windows up to `size` chars; never split a line."""
    windows, cur, cur_len = [], [], 0
    for ln in lines:
        if not ln.strip():
            continue
        add = len(ln) + 1
        if cur and cur_len + add > size:
            windows.append(cur)
            cur = cur[-overlap_lines:] if overlap_lines else []  # carry a little context
            cur_len = sum(len(x) + 1 for x in cur)
        cur.append(ln)
        cur_len += add
    if cur:
        windows.append(cur)
    return windows


def chunk_pages_structured(doc_id: str, pages: list[Page], company_name: str) -> list[Chunk]:
    ticker, fy = _doc_bits(doc_id)
    chunks: list[Chunk] = []
    idx = 0
    for page in pages:
        lines = page.text.split("\n")
        heading = _detect_heading(lines)
        header = f"{company_name} ({ticker}) FY{fy} 10-K"
        if heading:
            header += f" — {heading}"
        for win in _line_windows(lines, CHUNK_CHARS):
            body = "\n".join(win).strip()
            if not body:
                continue
            # CONTEXT_PREFIX toggles whether we prepend the per-page header (sweep variable)
            text = f"{header}\n{body}" if CONTEXT_PREFIX else body
            chunks.append(Chunk(
                doc_id=doc_id, pdf_page=page.pdf_page, printed_page=page.printed_page,
                chunk_index=idx, text=text,
                meta={"company": ticker, "fiscal_year": int(fy) if fy.isdigit() else None,
                      "section": heading},
            ))
            idx += 1
    return chunks
