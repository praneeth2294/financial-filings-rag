"""
users.py — user identity and document permissions.

The #1 production gap: without this, retrieval searches EVERY document for EVERY caller.
With private corpora that is silent data leakage — user A asks a question and receives content
from a filing only user B is cleared to see.

Model kept deliberately simple but correct in shape:
  - each user has an API key and a set of allowed companies ("*" = all)
  - retrieval converts that into a Qdrant payload filter, so restriction happens INSIDE the
    search, not by filtering results afterwards (post-filtering would leak via scores/counts
    and would silently return fewer results than requested)

SECURITY NOTE: we store only the SHA-256 of each API key, never the key itself — the same
reason a website stores password hashes. A leaked users.json cannot be replayed.
"""

import hashlib
import json
import secrets
from functools import lru_cache

from config import DATA_DIR

USERS_FILE = DATA_DIR / "users.json"

# Demo users seeded on first run. Keys are shown once at seed time, then only hashes persist.
_DEMO_USERS = [
    {"user_id": "admin", "name": "Admin (all filings)", "allowed_companies": ["*"],
     "api_key": "demo-admin-key"},
    {"user_id": "tech_analyst", "name": "Tech Analyst (Apple + Microsoft only)",
     "allowed_companies": ["AAPL", "MSFT"], "api_key": "demo-tech-key"},
    {"user_id": "guest", "name": "Guest (Apple only)", "allowed_companies": ["AAPL"],
     "api_key": "demo-guest-key"},
]


def hash_key(api_key: str) -> str:
    return hashlib.sha256(api_key.encode()).hexdigest()


def _seed() -> list[dict]:
    users = [{"user_id": u["user_id"], "name": u["name"],
              "allowed_companies": u["allowed_companies"],
              "api_key_sha256": hash_key(u["api_key"])} for u in _DEMO_USERS]
    USERS_FILE.parent.mkdir(parents=True, exist_ok=True)
    USERS_FILE.write_text(json.dumps(users, indent=2), encoding="utf-8")
    return users


@lru_cache(maxsize=1)
def _users() -> list[dict]:
    if USERS_FILE.exists():
        return json.loads(USERS_FILE.read_text(encoding="utf-8"))
    return _seed()


def authenticate(api_key: str | None) -> dict | None:
    """Return the user record for a valid API key, else None.

    Uses a constant-time comparison so an attacker cannot learn a key byte-by-byte from
    response timing.
    """
    if not api_key:
        return None
    digest = hash_key(api_key)
    for u in _users():
        if secrets.compare_digest(digest, u["api_key_sha256"]):
            return u
    return None


def allowed_companies(user: dict) -> list[str] | None:
    """None means unrestricted; otherwise the tickers this user may search."""
    allowed = user.get("allowed_companies", [])
    return None if "*" in allowed else list(allowed)


def scope_key(user: dict) -> str:
    """Stable identifier for the user's permission scope.

    MUST be part of the semantic-cache key: two users asking the same question may be
    entitled to different answers, so a cache keyed only on the question would leak.
    """
    allowed = allowed_companies(user)
    return "all" if allowed is None else ",".join(sorted(allowed))


def add_user(user_id: str, name: str, allowed: list[str]) -> str:
    """Create a user, returning the generated API key (shown once, stored only as a hash)."""
    key = f"{user_id}-{secrets.token_urlsafe(24)}"
    users = list(_users())
    users.append({"user_id": user_id, "name": name, "allowed_companies": allowed,
                  "api_key_sha256": hash_key(key)})
    USERS_FILE.write_text(json.dumps(users, indent=2), encoding="utf-8")
    _users.cache_clear()
    return key
