"""SQLite-backed conversational memory with rolling summarization."""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional

from configs.settings import get_settings


@dataclass
class ChatMessage:
    role: str
    content: str
    ts: float


class MemoryStore:
    """Persistent sessions, messages, and optional rolling summaries."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        p = db_path or get_settings().sqlite_path
        self._path = Path(p)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self._path))

    def _init_db(self) -> None:
        with self._connect() as c:
            c.execute(
                """CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    created REAL NOT NULL,
                    summary TEXT
                )"""
            )
            c.execute(
                """CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    ts REAL NOT NULL,
                    meta TEXT,
                    FOREIGN KEY(session_id) REFERENCES sessions(id)
                )"""
            )
            c.commit()

    def new_session(self) -> str:
        sid = str(uuid.uuid4())
        with self._connect() as c:
            c.execute(
                "INSERT INTO sessions (id, created) VALUES (?, ?)",
                (sid, time.time()),
            )
            c.commit()
        return sid

    def append_message(
        self,
        session_id: str,
        role: str,
        content: str,
        meta: Optional[dict] = None,
    ) -> None:
        with self._connect() as c:
            c.execute(
                """INSERT INTO messages (session_id, role, content, ts, meta)
                   VALUES (?, ?, ?, ?, ?)""",
                (session_id, role, content, time.time(), json.dumps(meta or {})),
            )
            c.commit()

    def get_messages(self, session_id: str, limit: int = 50) -> List[ChatMessage]:
        with self._connect() as c:
            cur = c.execute(
                """SELECT role, content, ts FROM (
                       SELECT id, role, content, ts FROM messages
                       WHERE session_id = ? ORDER BY id DESC LIMIT ?
                   ) ORDER BY id ASC""",
                (session_id, limit),
            )
            rows = cur.fetchall()
        return [ChatMessage(role=r[0], content=r[1], ts=r[2]) for r in rows]

    def set_summary(self, session_id: str, summary: str) -> None:
        with self._connect() as c:
            c.execute(
                "UPDATE sessions SET summary = ? WHERE id = ?",
                (summary, session_id),
            )
            c.commit()

    def get_summary(self, session_id: str) -> Optional[str]:
        with self._connect() as c:
            cur = c.execute("SELECT summary FROM sessions WHERE id = ?", (session_id,))
            row = cur.fetchone()
        return row[0] if row and row[0] else None

    def should_summarize(self, session_id: str, threshold: int = 24) -> bool:
        with self._connect() as c:
            cur = c.execute(
                "SELECT COUNT(*) FROM messages WHERE session_id = ?",
                (session_id,),
            )
            n = cur.fetchone()[0]
        return n >= threshold and not self.get_summary(session_id)
