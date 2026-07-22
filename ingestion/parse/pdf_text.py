"""
pdf_text.py — parsing: pull plain text out of a PDF, page by page.

Also resolves the PRINTED page number — the number a human sees at the bottom of the page,
which is what a citation must point to. It differs from the PDF page index because filings
have unnumbered cover/TOC pages (offsets we measured: AAPL -4, MSFT -1, GOOGL -2, NVDA -3,
META -35).

Footer formats vary by company:
    AAPL : "Apple Inc. | 2023 Form 10-K | 28"
    MSFT : "58"        NVDA/META : "50" / "89"        GOOGL : "52."

Strategy: read a candidate number from the bottom of each page, then take the MODE of
(printed - pdf_page) across the document as its offset. Stray table numbers produce random
offsets and are outvoted; the true page numbers agree. The offset is then applied to EVERY
page, so pages whose footer didn't extract still get a correct printed number.

This is the SIMPLE parser (text only). Tables/figures/OCR remain future work.
"""

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import fitz  # PyMuPDF

# "Apple Inc. | 2023 Form 10-K | 28"
_LABELLED = re.compile(r"Form\s*10-K\s*\|\s*(\d{1,4})", re.IGNORECASE)
# a line that is nothing but a page number, optionally "52."
_BARE_NUMBER = re.compile(r"^(\d{1,4})\.?$")
# how many trailing lines to inspect for the footer
_FOOTER_LINES = 3
# require the dominant offset to explain at least this share of candidates
_MIN_AGREEMENT = 0.30


@dataclass
class Page:
    pdf_page: int              # 1-based page within the PDF file
    printed_page: int | None   # the number printed on the page (what we cite)
    text: str


def _candidate_printed(text: str) -> int | None:
    """Read a printed page number from the bottom of a page, if present."""
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    for ln in reversed(lines[-_FOOTER_LINES:]):
        m = _LABELLED.search(ln)
        if m:
            return int(m.group(1))
        m = _BARE_NUMBER.match(ln)
        if m:
            n = int(m.group(1))
            if 1 <= n <= 500:          # plausible page number, not a stray figure
                return n
    return None


def _resolve_printed(pdf_pages: list[int], candidates: dict[int, int]) -> dict[int, int]:
    """Map pdf_page -> printed_page.

    A single document-wide offset does NOT work: unnumbered pages accumulate, so the offset
    drifts (Apple runs -3 early, -5 late). Instead we trust the numbers actually printed on
    the page, keep only those forming a plausible increasing sequence (which rejects stray
    table figures, e.g. a TOC page yielding "57"), and interpolate the gaps.
    """
    accepted: dict[int, int] = {}
    last_pdf = last_printed = None

    for pdf_page in pdf_pages:
        c = candidates.get(pdf_page)
        if c is None:
            continue
        if last_printed is None:
            if c <= 5:                      # seed only on an early page number
                accepted[pdf_page] = c
                last_pdf, last_printed = pdf_page, c
            continue
        gap = pdf_page - last_pdf
        # must increase, and not by more than the pages we skipped (+ slack)
        if last_printed < c <= last_printed + gap + 2:
            accepted[pdf_page] = c
            last_pdf, last_printed = pdf_page, c

    if not accepted:
        return {}

    # fill gaps: pages between/after known anchors continue the numbering
    resolved: dict[int, int] = {}
    anchors = sorted(accepted)
    first = anchors[0]
    for pdf_page in pdf_pages:
        if pdf_page in accepted:
            resolved[pdf_page] = accepted[pdf_page]
        elif pdf_page > first:
            prev = max(a for a in anchors if a < pdf_page)
            resolved[pdf_page] = accepted[prev] + (pdf_page - prev)
        # pages before the first numbered page are front matter -> left unset
    return resolved


def parse_pdf(pdf_path: str | Path) -> list[Page]:
    """Return non-empty pages with printed page numbers resolved."""
    doc = fitz.open(pdf_path)
    raw: list[tuple[int, str]] = []
    candidates: dict[int, int] = {}

    for i, page in enumerate(doc):
        text = page.get_text().strip()
        if not text:
            continue
        pdf_page = i + 1
        raw.append((pdf_page, text))
        found = _candidate_printed(text)
        if found is not None:
            candidates[pdf_page] = found
    doc.close()

    resolved = _resolve_printed([p for p, _ in raw], candidates)
    return [Page(pdf_page=pdf_page, printed_page=resolved.get(pdf_page), text=text)
            for pdf_page, text in raw]
