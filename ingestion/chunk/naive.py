"""
naive.py — Sprint 1 chunking: fixed-size sliding window over each page's text.

This is deliberately dumb (the walking skeleton). It splits each page into overlapping
character windows, trying not to cut mid-word. Sprint 3 replaces this with structure-aware
chunking that keeps tables whole and splits on section headings.
"""

from dataclasses import dataclass, field

from config import CHUNK_CHARS, CHUNK_OVERLAP
from ingestion.parse.pdf_text import Page


@dataclass
class Chunk:
    doc_id: str
    pdf_page: int
    printed_page: int | None
    chunk_index: int
    text: str
    meta: dict = field(default_factory=dict)


def _window(text: str, size: int, overlap: int) -> list[str]:
    """Slide a window of `size` chars with `overlap`, snapping to nearby whitespace."""
    if len(text) <= size:
        return [text]
    out, start = [], 0
    step = size - overlap
    while start < len(text):
        end = min(start + size, len(text))
        # snap the end back to the last space so we don't cut a word in half
        if end < len(text):
            space = text.rfind(" ", start + step, end)
            if space != -1:
                end = space
        out.append(text[start:end].strip())
        if end >= len(text):
            break
        start = end - overlap
    return [c for c in out if c]


def chunk_pages(doc_id: str, pages: list[Page]) -> list[Chunk]:
    """Turn parsed pages into chunks, carrying page metadata for citations."""
    chunks: list[Chunk] = []
    idx = 0
    for page in pages:
        for piece in _window(page.text, CHUNK_CHARS, CHUNK_OVERLAP):
            chunks.append(Chunk(
                doc_id=doc_id,
                pdf_page=page.pdf_page,
                printed_page=page.printed_page,
                chunk_index=idx,
                text=piece,
            ))
            idx += 1
    return chunks
