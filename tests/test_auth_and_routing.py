"""Auth/permissions, the general-vs-RAG router, and follow-up detection.

These guard security and safety behaviour, so they must not regress silently.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from auth import users as auth  # noqa: E402
from conversation.rewrite import looks_dependent  # noqa: E402
from generation.router import GENERAL, RAG, route  # noqa: E402


class TestAuth:
    def test_valid_key_authenticates(self):
        assert auth.authenticate("demo-admin-key")["user_id"] == "admin"

    def test_bad_or_missing_key_rejected(self):
        assert auth.authenticate("not-a-real-key") is None
        assert auth.authenticate(None) is None
        assert auth.authenticate("") is None

    def test_keys_are_never_stored_in_plaintext(self):
        """A leaked users.json must not be replayable."""
        raw = auth.USERS_FILE.read_text(encoding="utf-8")
        assert "demo-admin-key" not in raw
        assert "api_key_sha256" in raw

    def test_permission_scopes(self):
        assert auth.allowed_companies(auth.authenticate("demo-admin-key")) is None   # all
        assert auth.allowed_companies(auth.authenticate("demo-guest-key")) == ["AAPL"]
        assert set(auth.allowed_companies(auth.authenticate("demo-tech-key"))) == {"AAPL", "MSFT"}

    def test_scope_key_differs_per_entitlement(self):
        """The cache key must differ, or one user could be served another's answer."""
        admin = auth.scope_key(auth.authenticate("demo-admin-key"))
        guest = auth.scope_key(auth.authenticate("demo-guest-key"))
        assert admin != guest


class TestRouter:
    def test_financial_questions_stay_grounded(self):
        for q in ["What was Apple's net income in FY2023?",
                  "How much did Microsoft spend on R&D?",
                  "What are Meta's risk factors?",
                  "Total revenue 2023?",
                  "What is the gross margin?"]:
            assert route(q) == RAG, f"must be grounded: {q}"

    def test_clearly_general_questions_allowed(self):
        for q in ["what is 2+2", "2+2", "hello", "who are you",
                  "Who is the president of America?"]:
            assert route(q) == GENERAL, f"should be general: {q}"

    def test_unknown_intent_defaults_to_grounded(self):
        """Bias must be toward RAG: a wrongly-general financial answer is the dangerous error."""
        assert route("What was the number for the third one?") == RAG
        assert route("Tell me about the segment breakdown") == RAG

    def test_company_mention_forces_rag_even_if_chatty(self):
        assert route("hey, what about Apple?") == RAG


class TestFollowUpDetection:
    def test_dependent_questions_detected(self):
        for q in ["What about 2022?", "And Microsoft?", "2022?", "What about it?",
                  "and the same for 2021"]:
            assert looks_dependent(q), f"should need context: {q}"

    def test_standalone_questions_not_rewritten(self):
        for q in ["What was Apple's net income in FY2023?",
                  "How much did Microsoft spend on research and development in FY2022?"]:
            assert not looks_dependent(q), f"should stand alone: {q}"
