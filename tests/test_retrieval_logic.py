"""Query-filter extraction and eval metrics — pure logic, no models required."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.metrics import first_hit_rank, is_evidence, recall_at_k, reciprocal_rank  # noqa: E402
from ingestion.chunk.naive import _window  # noqa: E402
from retrieval.query_filters import extract_filters  # noqa: E402


class TestQueryFilters:
    def test_extracts_company_and_year(self):
        assert extract_filters("What was Apple's net income in FY2023?") == {
            "company": "AAPL", "fiscal_year": 2023}

    def test_company_aliases(self):
        assert extract_filters("Alphabet revenue 2023")["company"] == "GOOGL"
        assert extract_filters("Google revenue 2023")["company"] == "GOOGL"
        assert extract_filters("Facebook revenue 2021")["company"] == "META"

    def test_year_forms(self):
        assert extract_filters("Apple FY2024 revenue")["fiscal_year"] == 2024
        assert extract_filters("Apple revenue in 2024")["fiscal_year"] == 2024

    def test_no_filter_when_absent(self):
        assert extract_filters("What are the main risk factors?") == {}


class TestMetrics:
    chunk = {"doc_id": "AAPL_10-K_FY2023", "text": "Net income $ 96,995 for the year"}

    def test_evidence_requires_right_doc_and_value(self):
        assert is_evidence(self.chunk, "AAPL_10-K_FY2023", "96,995")
        assert not is_evidence(self.chunk, "MSFT_10-K_FY2023", "96,995")  # wrong doc
        assert not is_evidence(self.chunk, "AAPL_10-K_FY2023", "11,111")  # wrong value

    def test_matching_ignores_spacing_and_dollar_signs(self):
        c = {"doc_id": "D", "text": "Net income $ 96,995"}
        assert is_evidence(c, "D", "$96,995")

    def test_rank_and_mrr(self):
        chunks = [{"doc_id": "D", "text": "nothing"},
                  {"doc_id": "D", "text": "value 42 here"}]
        assert first_hit_rank(chunks, "D", "42") == 2
        assert first_hit_rank(chunks, "D", "999") is None
        assert recall_at_k(2, 5) == 1 and recall_at_k(2, 1) == 0
        assert reciprocal_rank(2) == 0.5 and reciprocal_rank(None) == 0.0


class TestNaiveChunking:
    def test_short_text_is_one_chunk(self):
        assert _window("hello world", 1000, 150) == ["hello world"]

    def test_long_text_splits_with_overlap(self):
        text = " ".join(f"word{i}" for i in range(500))
        chunks = _window(text, 200, 50)
        assert len(chunks) > 1
        assert all(len(c) <= 210 for c in chunks)   # roughly bounded

    def test_no_content_is_lost(self):
        text = " ".join(f"w{i}" for i in range(200))
        joined = "".join(_window(text, 100, 20)).replace(" ", "")
        for token in ("w0", "w100", "w199"):
            assert token in joined
