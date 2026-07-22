"""Regression tests for three bugs found by using the UI.

1. "what is today's date?" was routed to RAG; the model then read a date printed inside a
   filing ("October 2, 2015") and reported it as today's date — confidently wrong.
2. "who is narendra modi?" was refused as "not in the filings" — it is general knowledge.
3. "what is 2+2?" was mislabelled a FOLLOW-UP, because any short question without a company
   name was treated as conversation-dependent.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from conversation.rewrite import looks_dependent  # noqa: E402
from generation.router import GENERAL, RAG, SYSTEM, route, system_answer  # noqa: E402


class TestDateTimeQuestions:
    """Bug 1: neither the filings nor a frozen model know the current date. The server does."""

    def test_date_questions_route_to_system(self):
        for q in ["what is today's date?", "What is the current date",
                  "what day is it", "what time is it", "what is today"]:
            assert route(q) == SYSTEM, f"should be answered by the server: {q}"

    def test_system_answer_is_real_and_labelled(self):
        from datetime import datetime
        ans = system_answer("what is today's date?")
        assert ans is not None
        assert str(datetime.now().year) in ans          # the actual current year
        assert "not information from the filings" in ans  # never mistaken for a filing fact

    def test_non_date_questions_unaffected(self):
        assert system_answer("What was Apple's net income in FY2023?") is None


class TestGeneralKnowledge:
    """Bug 2: 'who is <person>' is general knowledge, not a filings question."""

    def test_who_is_person_is_general(self):
        for q in ["who is narendra modi?", "Who is the president of America?",
                  "who was Alan Turing"]:
            assert route(q) == GENERAL, f"should be general knowledge: {q}"

    def test_who_is_about_a_covered_company_stays_grounded(self):
        """A company mention must still win — this is answerable from the filings."""
        assert route("who is the CEO of Apple?") == RAG
        assert route("who are Microsoft's competitors?") == RAG

    def test_other_general_forms(self):
        for q in ["what is the capital of France?", "define inflation", "what is 2+2?"]:
            assert route(q) == GENERAL, f"should be general: {q}"


class TestFollowUpFalsePositives:
    """Bug 3: standalone questions were being rewritten as follow-ups."""

    def test_standalone_short_questions_not_dependent(self):
        for q in ["what is 2+2?", "what is the capital of France?", "hello"]:
            assert not looks_dependent(q), f"wrongly treated as a follow-up: {q}"

    def test_real_follow_ups_still_detected(self):
        for q in ["What about 2022?", "And Microsoft?", "2022?", "what about it?"]:
            assert looks_dependent(q), f"missed a real follow-up: {q}"
