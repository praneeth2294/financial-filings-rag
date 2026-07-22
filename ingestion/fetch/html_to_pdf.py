"""
html_to_pdf.py — Sprint 0, step 2: render each EDGAR HTML 10-K to a PDF.

Why we do this (see the format decision in the design docs):
  - Enterprise document RAG is overwhelmingly PDF-based, so we build the PDF pipeline;
    the skill transfers far beyond SEC filings.
  - We render the LOCAL HTML we already downloaded. (Rendering from the live SEC URL is
    blocked — SEC detects headless browsers as "undeclared automated tools" — but plain
    `requests` for individual assets is fine, so we pre-download the referenced images.)
  - We first fetch the filing's referenced images (most importantly the stock-performance
    CHART) into the same folder so they resolve on render and appear in the PDF, keeping
    the vision path exercisable. Without this the charts render blank.
  - Headless Chromium (Playwright) is the industry-standard, highest-fidelity HTML->PDF tool.

Reads:  data/registry.json  and  data/raw_filings/*.htm  (from fetch_edgar.py)
Writes: data/pdf_filings/<doc_id>.pdf  +  adds pdf_path/pdf_pages/images_fetched to registry.

Run:  python html_to_pdf.py
"""

import json
import re
import time
from pathlib import Path
from urllib.parse import urljoin

import requests
from playwright.sync_api import sync_playwright
from pypdf import PdfReader

# ingestion/fetch/html_to_pdf.py -> parents[2] is the project root (D:\Rag).
DATA_DIR = Path(__file__).resolve().parents[2] / "data"
REGISTRY_JSON = DATA_DIR / "registry.json"
RAW_DIR = DATA_DIR / "raw_filings"
PDF_DIR = DATA_DIR / "pdf_filings"

USER_AGENT = "RAG-Financial-Learning-Project praneeth@outlook.com"
NAV_TIMEOUT_MS = 90_000

session = requests.Session()
session.headers.update({"User-Agent": USER_AGENT})

# matches src="..." on <img> tags; we only keep RELATIVE srcs (skip http/https/data URIs)
IMG_SRC_RE = re.compile(r'<img\b[^>]*?\bsrc\s*=\s*["\']([^"\']+)["\']', re.IGNORECASE)


def fetch_referenced_images(local_html: Path, source_url: str) -> int:
    """Download images the HTML references, into local_html's folder, so renders resolve them."""
    html = local_html.read_text(encoding="utf-8", errors="ignore")
    base = source_url.rsplit("/", 1)[0] + "/"        # the accession folder URL
    fetched = 0
    for src in set(IMG_SRC_RE.findall(html)):
        if src.startswith(("http://", "https://", "data:")):
            continue                                  # external/inline: nothing to fetch
        target = (local_html.parent / src).resolve()
        # keep the download inside our data dir; skip odd paths
        if RAW_DIR.resolve() not in target.parents and target.parent != RAW_DIR.resolve():
            continue
        if target.exists():
            fetched += 1
            continue
        img_url = urljoin(base, src)
        try:
            time.sleep(0.2)
            r = session.get(img_url, timeout=60)
            r.raise_for_status()
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(r.content)
            fetched += 1
        except requests.HTTPError:
            print(f"         (image not found, skipping: {src})")
    return fetched


def count_pdf_images(pdf_path: str) -> int:
    imgs = 0
    for pg in PdfReader(pdf_path).pages:
        res = pg.get("/Resources")
        if res and "/XObject" in res:
            xo = res["/XObject"].get_object()
            imgs += sum(1 for x in xo.values()
                        if x.get_object().get("/Subtype") == "/Image")
    return imgs


def main() -> None:
    registry = json.loads(REGISTRY_JSON.read_text(encoding="utf-8"))
    PDF_DIR.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()

        for entry in registry:
            local_html = Path(entry["local_path"])
            out_path = PDF_DIR / f"{entry['doc_id']}.pdf"

            n_imgs = fetch_referenced_images(local_html, entry["source_url"])

            if out_path.exists():
                print(f"  [skip] {out_path.name} already present")
            else:
                print(f"  [pdf ] {out_path.name}  (images fetched: {n_imgs})")
                page.goto(local_html.resolve().as_uri(),
                          wait_until="load", timeout=NAV_TIMEOUT_MS)
                page.pdf(
                    path=str(out_path),
                    format="A4",
                    print_background=True,
                    margin={"top": "12mm", "bottom": "12mm", "left": "10mm", "right": "10mm"},
                )

            entry["pdf_path"] = str(out_path)
            entry["pdf_pages"] = len(PdfReader(str(out_path)).pages)
            entry["images_fetched"] = n_imgs
            print(f"         -> {entry['pdf_pages']} pages, {count_pdf_images(str(out_path))} images in PDF")

        browser.close()

    REGISTRY_JSON.write_text(json.dumps(registry, indent=2), encoding="utf-8")
    total_pages = sum(e["pdf_pages"] for e in registry)
    print(f"\nDone. {len(registry)} PDFs in {PDF_DIR}")
    print(f"Total pages across corpus: {total_pages}")


if __name__ == "__main__":
    main()
