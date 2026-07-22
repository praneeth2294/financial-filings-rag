"""
verify_golden2.py — gather evidence for the remaining golden questions:
  - one more income statement (META FY2024) for multi-hop ratios/growth
  - stock-performance CHART pages (NVDA FY2023, MSFT FY2023) for chart questions
  - text-lookup SECTION pages (risk factors, segments, etc.) — dumped as text

Renders images to the scratchpad golden/ dir and prints located pages + section text.
Run:  uv run python tools/verify_golden2.py
"""

import re
from pathlib import Path

import fitz

ROOT = Path(__file__).resolve().parents[1]
PDF_DIR = ROOT / "data" / "pdf_filings"
OUT_DIR = Path(r"C:\Users\01691\AppData\Local\Temp\claude\D--Rag"
               r"\f47cfa19-b66c-4bc8-8ca8-39fa4bece89a\scratchpad\golden")

FOOTER_RE = re.compile(r"Form\s*10-K\s*\|\s*(\d+)", re.IGNORECASE)


def printed_page(text: str) -> str:
    m = FOOTER_RE.search(text)
    return m.group(1) if m else "?"


def first_page_all(doc, groups) -> int:
    for i, page in enumerate(doc):
        low = page.get_text().lower()
        if all(any(t in low for t in g) for g in groups):
            return i
    return -1


def render(doc, i, name):
    doc[i].get_pixmap(dpi=120).save(OUT_DIR / name)


# ---- A) META FY2024 income statement (image) ----
def meta_income():
    doc = fitz.open(PDF_DIR / "META_10-K_FY2024.pdf")
    i = first_page_all(doc, [
        ["statements of income"], ["net income"],
        ["cost of revenue", "costs and expenses"], ["accompanying notes"],
    ])
    render(doc, i, "q024_META_10-K_FY2024_income.png")
    print(f"META FY2024 income -> PDF page {i} | printed {printed_page(doc[i].get_text())}")
    doc.close()


# ---- B) stock-performance charts (image) ----
def chart(doc_id, out_name):
    doc = fitz.open(PDF_DIR / f"{doc_id}.pdf")
    i = first_page_all(doc, [["cumulative total return", "stock performance", "performance graph"]])
    if i < 0:
        i = first_page_all(doc, [["comparison of"]])
    render(doc, i, out_name)
    print(f"{doc_id} chart -> PDF page {i} | printed {printed_page(doc[i].get_text())}")
    doc.close()


# ---- C) text-lookup section pages (text dump) ----
TEXT_SECTIONS = [
    ("q001", "AAPL_10-K_FY2023",  [["item 1a"], ["risk factors"]]),
    ("q002", "MSFT_10-K_FY2023",  [["segment"], ["productivity and business processes",
                                                  "intelligent cloud", "more personal computing"]]),
    ("q003", "NVDA_10-K_FY2023",  [["competition"]]),
    ("q004", "GOOGL_10-K_FY2022", [["research and development"]]),
    ("q005", "META_10-K_FY2023",  [["human capital"]]),
    ("q006", "AAPL_10-K_FY2022",  [["item 3"], ["legal proceedings"]]),
    ("q007", "NVDA_10-K_FY2022",  [["supply"], ["risk"]]),
]


def text_sections():
    for qid, doc_id, groups in TEXT_SECTIONS:
        doc = fitz.open(PDF_DIR / f"{doc_id}.pdf")
        i = first_page_all(doc, groups)
        text = doc[i].get_text() if i >= 0 else ""
        snippet = " ".join(text.split())[:900]
        print(f"\n--- {qid} {doc_id} -> PDF page {i} | printed {printed_page(text)} ---")
        print(snippet)
        doc.close()


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta_income()
    chart("NVDA_10-K_FY2023", "q018_NVDA_chart.png")
    chart("MSFT_10-K_FY2023", "q019_MSFT_chart.png")
    text_sections()


if __name__ == "__main__":
    main()
