"""
verify_golden.py — locate + render the source page for each golden question.

For each question we say which filing and which financial statement the answer lives on.
The script finds the best-matching page, extracts the target line's text, reads the PRINTED
page number from the footer, and renders the page to an image so a human can verify the number.

It does NOT decide the final answer — it surfaces evidence. The human confirms.

Run:  uv run python tools/verify_golden.py
"""

import re
from pathlib import Path

import fitz  # PyMuPDF

ROOT = Path(__file__).resolve().parents[1]
PDF_DIR = ROOT / "data" / "pdf_filings"
OUT_DIR = Path(r"C:\Users\01691\AppData\Local\Temp\claude\D--Rag"
               r"\f47cfa19-b66c-4bc8-8ca8-39fa4bece89a\scratchpad\golden")

# A statement page must contain ALL of these line-items together. This picks the PRIMARY
# statement (in Item 8) and skips notes/MD&A pages that merely reference the titles.
STATEMENT_REQUIRED = {
    "income": [
        ["statements of operations", "statements of income", "income statements"],  # title heading
        ["net income"],
        ["cost of sales", "cost of revenue", "cost of revenues", "costs and expenses"],  # a real line item
        ["accompanying notes", "notes to consolidated", "notes to the consolidated"],  # statement footer, not MD&A
    ],
    "balance": [
        ["balance sheet", "statements of financial position"],  # title heading
        ["total assets"],
        ["total liabilities"],
        ["accompanying notes", "notes to consolidated", "notes to the consolidated"],
    ],
}

# one spec per golden question
QUESTIONS = [
    {"id": "q008", "doc": "MSFT_10-K_FY2023",  "stmt": "income",  "line": "Total revenue"},
    {"id": "q009", "doc": "AAPL_10-K_FY2023",  "stmt": "income",  "line": "Net income"},
    {"id": "q010", "doc": "GOOGL_10-K_FY2023", "stmt": "income",  "line": "Research and development"},
    {"id": "q011", "doc": "NVDA_10-K_FY2024",  "stmt": "income",  "line": "Revenue"},
    {"id": "q012", "doc": "META_10-K_FY2022",  "stmt": "income",  "line": "Total costs and expenses"},
    {"id": "q013", "doc": "AAPL_10-K_FY2021",  "stmt": "income",  "line": "Gross margin"},
    {"id": "q014", "doc": "MSFT_10-K_FY2022",  "stmt": "balance",  "line": "Cash and cash equivalents"},
    {"id": "q015", "doc": "GOOGL_10-K_FY2023", "stmt": "income",  "line": "Diluted"},
    {"id": "q016", "doc": "META_10-K_FY2023",  "stmt": "balance",  "line": "stockholders"},
]

FOOTER_PAGE_RE = re.compile(r"Form\s*10-K\s*\|\s*(\d+)", re.IGNORECASE)


def find_statement_page(doc: fitz.Document, stmt: str) -> int:
    """Return the FIRST PDF page containing every required line-item group."""
    groups = STATEMENT_REQUIRED[stmt]
    for i, page in enumerate(doc):
        low = page.get_text().lower()
        if all(any(tok in low for tok in group) for group in groups):
            return i
    return 0  # fallback


def printed_page(text: str) -> str:
    m = FOOTER_PAGE_RE.search(text)
    return m.group(1) if m else "?"


def target_lines(text: str, line: str) -> list[str]:
    """Return text lines that contain the target label (case-insensitive)."""
    out = []
    for ln in text.splitlines():
        if line.lower() in ln.lower() and ln.strip():
            out.append(ln.strip())
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for q in QUESTIONS:
        pdf = PDF_DIR / f"{q['doc']}.pdf"
        doc = fitz.open(pdf)
        i = find_statement_page(doc, q["stmt"])
        page = doc[i]
        text = page.get_text()
        lines = target_lines(text, q["line"])

        img_path = OUT_DIR / f"{q['id']}_{q['doc']}.png"
        page.get_pixmap(dpi=120).save(img_path)

        print(f"\n{q['id']}  {q['doc']}  [{q['stmt']} statement]")
        print(f"  PDF page {i} | printed page {printed_page(text)} | img: {img_path.name}")
        print(f"  target='{q['line']}' matched lines:")
        for ln in lines[:4]:
            print(f"     {ln}")
        if not lines:
            print("     (label not found as a text line — check the rendered image)")
        doc.close()


if __name__ == "__main__":
    main()
