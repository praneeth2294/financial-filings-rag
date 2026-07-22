"""
store.py — per-session conversation history.

Multi-turn is the difference between "a search box" and "a chatbot". Without it,
"What about 2022?" is meaningless because every question is treated as the first.

SQLite rather than JSON files: concurrent API workers would corrupt a shared JSON file, and
SQLite gives us safe concurrent appends with zero extra infrastructure. (In the full design
this table lives in Postgres alongside users and feedback.)

COST NOTE from the design doc: unbounded history silently inflates every prompt, so reads are
windowed to the last N turns rather than the whole conversation.
"""

import sqlite3
import threading
from datetime import datetime, timezone

from config import CONVERSATION_WINDOW, DATA_DIR

DB_FILE = DATA_DIR / "conversations.db"
_lock = threading.Lock()


def _conn() -> sqlite3.Connection:
    DB_FILE.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_FILE, check_same_thread=False)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS turns (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            user_id    TEXT,
            question   TEXT NOT NULL,
            answer     TEXT NOT NULL,
            ts         TEXT NOT NULL
        )""")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_session ON turns(session_id, id)")
    return conn


def add_turn(session_id: str, user_id: str | None, question: str, answer: str) -> None:
    with _lock, _conn() as conn:
        conn.execute(
            "INSERT INTO turns (session_id, user_id, question, answer, ts) VALUES (?,?,?,?,?)",
            (session_id, user_id, question, answer,
             datetime.now(timezone.utc).isoformat(timespec="seconds")))


def history(session_id: str, limit: int = CONVERSATION_WINDOW) -> list[dict]:
    """Most recent turns for a session, oldest first (the order a prompt needs)."""
    with _lock, _conn() as conn:
        rows = conn.execute(
            "SELECT question, answer, ts FROM turns WHERE session_id=? ORDER BY id DESC LIMIT ?",
            (session_id, limit)).fetchall()
    return [{"question": q, "answer": a, "ts": t} for q, a, t in reversed(rows)]


def clear(session_id: str) -> int:
    with _lock, _conn() as conn:
        cur = conn.execute("DELETE FROM turns WHERE session_id=?", (session_id,))
        return cur.rowcount


def stats() -> dict:
    with _lock, _conn() as conn:
        turns = conn.execute("SELECT COUNT(*) FROM turns").fetchone()[0]
        sessions = conn.execute("SELECT COUNT(DISTINCT session_id) FROM turns").fetchone()[0]
    return {"sessions": sessions, "turns": turns}
