"""
make_noisy_pdf.py — synthesize a realistic "scanned" 10-K for OCR practice.

Why this exists:
  Our corpus PDFs are rendered from clean HTML, so they have a perfect text layer and
  crisp tables. Real enterprise documents are often SCANNED: skewed, speckled, JPEG-
  compressed, and with NO text layer at all — you must OCR them. That is the hardest part
  of PDF ingestion, and our clean corpus never exercises it. So we deliberately create one
  noisy, image-only filing to learn on in Sprint 3.

What it does (per page of a clean source PDF):
  1. render the page to an image (~150 DPI)
  2. grayscale it (scanners are usually grayscale)
  3. rotate a tiny random angle (paper never feeds in perfectly straight)
  4. add gaussian sensor noise + a faint blur (scanner optics)
  5. jitter brightness/contrast (uneven lighting)
  6. re-encode as JPEG (lossy, like a real scan)
  7. place the image as a full page in a NEW pdf with NO text layer

Result: a PDF that looks photocopied and CANNOT be read with a text extractor — only OCR.

Reproducible: fixed random seed, so re-running produces the same file.

Run:  uv run python tools/make_noisy_pdf.py
"""

import io
import random
from pathlib import Path

import fitz  # PyMuPDF
import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
SOURCE_PDF = ROOT / "data" / "pdf_filings" / "AAPL_10-K_FY2024.pdf"
OUT_PDF = ROOT / "data" / "noisy_filings" / "AAPL_10-K_FY2024_scanned.pdf"

DPI = 150
SEED = 42
NOISE_SIGMA = 9.0        # gaussian noise strength
ROTATE_MAX_DEG = 1.2     # max skew in either direction


def degrade_page(pil: Image.Image, rng: random.Random) -> Image.Image:
    """Apply scanner-like degradation to one page image."""
    img = pil.convert("L")  # grayscale

    # 1) slight skew, filling exposed corners with paper-white
    angle = rng.uniform(-ROTATE_MAX_DEG, ROTATE_MAX_DEG)
    img = img.rotate(angle, resample=Image.BICUBIC, expand=False, fillcolor=245)

    # 2) gaussian sensor noise
    arr = np.asarray(img).astype(np.float32)
    noise = np.random.default_rng(rng.randint(0, 1_000_000)).normal(0, NOISE_SIGMA, arr.shape)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr)

    # 3) faint blur (optics softness)
    img = img.filter(ImageFilter.GaussianBlur(radius=0.4))

    # 4) uneven lighting: multiply by a value near 1.0
    factor = rng.uniform(0.92, 1.05)
    arr = np.clip(np.asarray(img).astype(np.float32) * factor, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def main() -> None:
    if not SOURCE_PDF.exists():
        raise SystemExit(f"source not found: {SOURCE_PDF} (run html_to_pdf.py first)")
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)

    src = fitz.open(SOURCE_PDF)
    out = fitz.open()
    zoom = DPI / 72.0
    matrix = fitz.Matrix(zoom, zoom)

    for i, page in enumerate(src):
        pix = page.get_pixmap(matrix=matrix)
        pil = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        noisy = degrade_page(pil, rng)

        # encode as JPEG (lossy — the tell-tale of a real scan)
        buf = io.BytesIO()
        noisy.save(buf, format="JPEG", quality=72)
        jpeg = buf.getvalue()

        # new page the same pixel size, image only (NO text layer)
        new_page = out.new_page(width=pix.width, height=pix.height)
        new_page.insert_image(new_page.rect, stream=jpeg)
        if (i + 1) % 20 == 0:
            print(f"  degraded {i + 1}/{src.page_count} pages")

    out.save(OUT_PDF, deflate=True)
    print(f"\nSaved noisy scan: {OUT_PDF}")
    print(f"  pages: {out.page_count} | size: {OUT_PDF.stat().st_size // 1024} KB")
    src.close()
    out.close()


if __name__ == "__main__":
    main()
