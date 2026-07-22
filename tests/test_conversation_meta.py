"""Regression tests for three bugs found by using the chat UI.

1. "what was my first question?" was routed to RAG. It searched 11,212 filing chunks and
   returned a random Meta sentence as the user's first question — the session history existed
   but was only ever used to rewrite follow-ups.
2. "what is the value if we multiply 100 with 56?" was routed to RAG. Arithmetic detection
   only matched digits-and-symbols, not the same sum written in words.
3. General mode fabricated: asked about the (fictional) "Cockroach Janata Party" it replied
   that it "was founded by former BJP leader Lal Krishna Advani".
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from conversation.meta import answer_about_conversation  # noqa: E402
from conversation.store import add_turn, clear  # noqa: E402
from generation.router import (CONVERSATION, GENERAL, RAG, GENERAL_SYSTEM,  # noqa: E402
                               is_about_conversation, route)


class TestConversationRouting:
    def test_meta_questions_route_to_conversation(self):
        for q in ["what was my first question if you remember?",
                  "what did I ask earlier?",
                  "summarize our conversation",
                  "what was my previous question"]:
            assert route(q) == CONVERSATION, f"should read the session log: {q}"

    def test_normal_questions_unaffected(self):
        assert route("What was Apple's net income in FY2023?") == RAG
        assert not is_about_conversation("What was Apple's net income in FY2023?")


class TestConversationAnswers:
    def setup_method(self):
        self.sid = "pytest-meta-session"
        clear(self.sid)

    def teardown_method(self):
        clear(self.sid)

    def test_reports_the_real_first_question(self):
        add_turn(self.sid, "u", "What was Apple's net income in FY2023?", "$96,995M")
        add_turn(self.sid, "u", "What about 2022?", "$99,803M")
        ans = answer_about_conversation("what was my first question?", self.sid)
        assert "net income in FY2023" in ans
        assert "2022" not in ans          # must not report the later turn

    def test_reports_the_previous_question(self):
        add_turn(self.sid, "u", "first one", "a")
        add_turn(self.sid, "u", "second one", "b")
        assert "second one" in answer_about_conversation("what was my last question?", self.sid)

    def test_empty_session_says_so_instead_of_guessing(self):
        ans = answer_about_conversation("what was my first question?", self.sid)
        assert "start of our conversation" in ans

    def test_no_session_is_handled(self):
        ans = answer_about_conversation("what was my first question?", None)
        assert "don't have a conversation history" in ans

    def test_meta_questions_are_excluded_from_the_log(self):
        """Asking 'what did I ask?' twice must not report the meta-question itself."""
        add_turn(self.sid, "u", "What was Apple's net income in FY2023?", "$96,995M")
        add_turn(self.sid, "u", "what was my first question?", "...")
        ans = answer_about_conversation("what was my first question?", self.sid)
        assert "net income" in ans


class TestWordArithmetic:
    def test_word_form_math_is_general(self):
        for q in ["what is the value if we multiply with the 100 with 56?",
                  "add 25 and 40", "what is 12 times 8", "divide 100 by 4"]:
            assert route(q) == GENERAL, f"arithmetic in words should be general: {q}"

    def test_financial_wording_still_grounded(self):
        """'add'/'times' near a company must NOT hijack a filings question."""
        assert route("What was Apple's revenue multiplied across segments in 2023?") == RAG


class TestHallucinationHardening:
    def test_prompt_tells_the_model_to_decline(self):
        low = GENERAL_SYSTEM.lower()
        assert "rather not guess" in low
        assert "do not invent" in low or "never invent" in low
