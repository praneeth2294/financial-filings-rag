"""Clean stage — REGRESSION TESTS for a bug that nearly destroyed the corpus.

The boilerplate detector normalizes digits ("page 47" and "page 48" -> "page ##") so repeated
footers match. That transformation also made EVERY financial figure look identical
("96,995" -> "#,#"), so numbers were about to be classified as repeated boilerplate and
deleted — silently removing the exact data the system exists to retrieve.

These tests lock in the two guards that fixed it:
  1. a line needs real words to be boilerplate-eligible (never bare numbers)
  2. unit-bearing lines ("in millions") are protected — losing units causes $13,931 vs $13.9B
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ingestion.clean.text_clean import clean_pages, find_boilerplate  # noqa: E402
from ingestion.parse.pdf_text import Page  # noqa: E402


def _pages(body_per_page: list[str], footer: str = "Apple Inc. | 2023 Form 10-K | {n}"):
    return [Page(pdf_page=i + 1, printed_page=i + 1,
                 text=f"{footer.format(n=i + 1)}\n{body}")
            for i, body in enumerate(body_per_page)]


class TestBoilerplateDetection:
    def test_repeated_footer_is_detected(self):
        pages = _pages([f"Some unique content {i}" for i in range(12)])
        boiler = find_boilerplate(pages)
        assert any("form" in b for b in boiler), f"footer not detected: {boiler}"

    def test_numeric_lines_are_never_boilerplate(self):
        """THE critical regression: figures must never be treated as page furniture."""
        pages = [Page(pdf_page=i + 1, printed_page=i + 1,
                      text="96,995\n(565)\n$\n13,931\nUnique prose line %d" % i)
                 for i in range(12)]
        boiler = find_boilerplate(pages)
        for numeric in ("#,#", "#", "(#)", "$"):
            assert numeric not in boiler, f"numeric pattern wrongly flagged: {numeric}"

    def test_unit_lines_are_protected(self):
        pages = [Page(pdf_page=i + 1, printed_page=i + 1,
                      text="(In millions)\nper share amounts\nUnique line %d" % i)
                 for i in range(12)]
        boiler = find_boilerplate(pages)
        assert not any("million" in b for b in boiler)
        assert not any("per share" in b for b in boiler)


class TestCleaning:
    def test_financial_figures_survive_cleaning(self):
        pages = _pages([f"Net income 96,995\nTotal net sales 383,285\nRow {i}"
                        for i in range(12)])
        text = " ".join(p.text for p in clean_pages(pages))
        assert "96,995" in text
        assert "383,285" in text

    def test_footer_is_removed(self):
        pages = _pages([f"Unique body {i}" for i in range(12)])
        text = " ".join(p.text for p in clean_pages(pages))
        assert "Form 10-K |" not in text

    def test_short_documents_are_left_alone(self):
        """With too few pages the repeat statistic is meaningless — don't guess."""
        pages = _pages(["a", "b"])
        assert find_boilerplate(pages) == set()
