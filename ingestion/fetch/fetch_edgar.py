"""
fetch_edgar.py — Sprint 0 corpus fetcher.

Downloads 10-K filings for our 5 companies (FY2020-2024) from SEC EDGAR and builds a
registry with metadata + content hashes. This is the first stage of the ingestion pipeline
(ingestion/fetch/ in the architecture doc).

Why each piece exists:
  - SEC requires a descriptive User-Agent with contact info (their fair-access policy).
    Requests without it get blocked. We set one below.
  - We map ticker -> CIK using SEC's official company_tickers.json (never hard-code CIKs).
  - We select 10-K filings and label each by FISCAL YEAR using its period-end (reportDate),
    because these companies' fiscal years end in different months (Apple=Sep, MSFT=Jun,
    NVDA=Jan, GOOGL/META=Dec). See the taxonomy doc.
  - We compute a sha256 content hash per file -> this is our idempotency key later:
    re-running won't re-download or duplicate unchanged filings.
  - We save a registry.json + registry.csv so every downstream stage (and the golden-answer
    verification) knows exactly what we have and where it came from.

Run:  python fetch_edgar.py
"""

import csv
import hashlib
import json
import time
from pathlib import Path

import requests

# ----------------------------------------------------------------------------- config
# SEC asks for a real contact in the User-Agent. Edit the email if you like.
USER_AGENT = "RAG-Financial-Learning-Project praneeth@outlook.com"

COMPANIES = {
    "AAPL": "Apple Inc.",
    "MSFT": "Microsoft Corporation",
    "GOOGL": "Alphabet Inc.",
    "NVDA": "NVIDIA Corporation",
    "META": "Meta Platforms, Inc.",
}
FISCAL_YEARS = {2020, 2021, 2022, 2023, 2024}
FORM_TYPE = "10-K"

# Store everything under the project's data/ folder (raw filings + registry).
# ingestion/fetch/fetch_edgar.py -> parents[2] is the project root (D:\Rag).
OUT_DIR = Path(__file__).resolve().parents[2] / "data" / "raw_filings"
REGISTRY_JSON = OUT_DIR.parent / "registry.json"
REGISTRY_CSV = OUT_DIR.parent / "registry.csv"

SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik10}.json"
SEC_ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{acc_nodash}/{doc}"

REQUEST_PAUSE = 0.25  # be polite; SEC allows up to 10 req/s, we stay well under
session = requests.Session()
session.headers.update({"User-Agent": USER_AGENT, "Accept-Encoding": "gzip, deflate"})


# ------------------------------------------------------------------------- helpers
def get(url: str) -> requests.Response:
    """GET with the required headers, a pause, and a clear error on failure."""
    time.sleep(REQUEST_PAUSE)
    r = session.get(url, timeout=60)
    r.raise_for_status()
    return r


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def ticker_to_cik() -> dict[str, str]:
    """Map each ticker to its 10-digit zero-padded CIK using SEC's official file."""
    print("Fetching SEC ticker->CIK map ...")
    data = get(SEC_TICKERS_URL).json()
    # file is {"0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."}, ...}
    lookup = {row["ticker"].upper(): f"{int(row['cik_str']):010d}" for row in data.values()}
    result = {}
    for tk in COMPANIES:
        if tk not in lookup:
            raise RuntimeError(f"Ticker {tk} not found in SEC map")
        result[tk] = lookup[tk]
        print(f"  {tk} -> CIK {lookup[tk]}")
    return result


def _scan_array_block(block: dict) -> list[dict]:
    """Turn one block of PARALLEL arrays into 10-K records for our fiscal years."""
    fields = ("form", "accessionNumber", "primaryDocument", "reportDate", "filingDate")
    out = []
    for i in range(len(block["accessionNumber"])):
        rec = {f: block[f][i] for f in fields}
        if rec["form"] != FORM_TYPE:
            continue
        if not rec["reportDate"]:
            continue
        # fiscal year = the YEAR of the period-end date (reportDate), e.g. 2023-09-30 -> 2023
        fy = int(rec["reportDate"][:4])
        if fy not in FISCAL_YEARS:
            continue
        rec["fiscal_year"] = fy
        out.append(rec)
    return out


def select_10k_filings(cik10: str) -> list[dict]:
    """Return the 10-K filings for the requested fiscal years for one company.

    The submissions API returns only the ~1000 most recent filings inline under
    filings.recent. Companies that file many forms (e.g. GOOGL, META with lots of
    insider Form 4s) push older 10-Ks into paginated shards listed in filings.files;
    we fetch those too so no fiscal year is silently missed.
    """
    data = get(SEC_SUBMISSIONS_URL.format(cik10=cik10)).json()
    filings = _scan_array_block(data["filings"]["recent"])

    for shard in data["filings"].get("files", []):
        shard_url = f"https://data.sec.gov/submissions/{shard['name']}"
        shard_data = get(shard_url).json()
        filings.extend(_scan_array_block(shard_data))

    # de-duplicate by accession number (a filing could appear in more than one block)
    seen, unique = set(), []
    for rec in filings:
        if rec["accessionNumber"] in seen:
            continue
        seen.add(rec["accessionNumber"])
        unique.append(rec)
    return unique


def download_filing(cik10: str, company: str, ticker: str, rec: dict) -> dict:
    """Download one filing's primary document and return its registry entry."""
    cik = int(cik10)
    acc_nodash = rec["accessionNumber"].replace("-", "")
    url = SEC_ARCHIVE_URL.format(cik=cik, acc_nodash=acc_nodash, doc=rec["primaryDocument"])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ext = Path(rec["primaryDocument"]).suffix or ".htm"
    local_name = f"{ticker}_10-K_FY{rec['fiscal_year']}{ext}"
    local_path = OUT_DIR / local_name

    # idempotency: if we already have this exact file, skip the download.
    if local_path.exists():
        content_hash = sha256_bytes(local_path.read_bytes())
        print(f"  [skip] {local_name} already present")
    else:
        print(f"  [get ] {local_name}  <-  {url}")
        content = get(url).content
        local_path.write_bytes(content)
        content_hash = sha256_bytes(content)

    return {
        "doc_id": f"{ticker}_10-K_FY{rec['fiscal_year']}",
        "company": company,
        "ticker": ticker,
        "cik": cik10,
        "fiscal_year": rec["fiscal_year"],
        "form": rec["form"],
        "accession_number": rec["accessionNumber"],
        "period_end_date": rec["reportDate"],   # the unambiguous fiscal-year anchor
        "filing_date": rec["filingDate"],
        "primary_document": rec["primaryDocument"],
        "source_url": url,
        "local_path": str(local_path),
        "file_bytes": local_path.stat().st_size,
        "content_sha256": content_hash,
    }


# ----------------------------------------------------------------------------- main
def main() -> None:
    ciks = ticker_to_cik()
    registry: list[dict] = []

    for ticker, company in COMPANIES.items():
        print(f"\n=== {company} ({ticker}) ===")
        filings = select_10k_filings(ciks[ticker])
        found_years = sorted(f["fiscal_year"] for f in filings)
        print(f"  found 10-K fiscal years: {found_years}")
        missing = sorted(FISCAL_YEARS - set(found_years))
        if missing:
            print(f"  !! missing years (check manually): {missing}")
        for rec in sorted(filings, key=lambda r: r["fiscal_year"]):
            registry.append(download_filing(ciks[ticker], company, ticker, rec))

    # write the registry in two formats
    REGISTRY_JSON.write_text(json.dumps(registry, indent=2), encoding="utf-8")
    with REGISTRY_CSV.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(registry[0].keys()))
        writer.writeheader()
        writer.writerows(registry)

    print(f"\nDone. {len(registry)} filings registered.")
    print(f"  files    : {OUT_DIR}")
    print(f"  registry : {REGISTRY_JSON}")
    print(f"  registry : {REGISTRY_CSV}")


if __name__ == "__main__":
    main()
