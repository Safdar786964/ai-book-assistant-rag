"""Persistent SQLite conversation memory and LangGraph checkpointer (Stage 5)."""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app import config
from app.services.retriever import RetrievedPassage


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_langgraph_checkpointer(db_path: Path | None = None):
    """Return a LangGraph `SqliteSaver` backed by `data/conversations.db`."""
    target = Path(db_path or config.CONVERSATIONS_DB_PATH)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        from langgraph.checkpoint.sqlite import SqliteSaver

        conn = sqlite3.connect(str(target), check_same_thread=False)
        saver = SqliteSaver(conn)
        saver.setup()
        return saver
    except ImportError:
        from langgraph.checkpoint.memory import MemorySaver

        return MemorySaver()


class SQLiteConversationMemory:
    """Stores conversation threads, messages, citations, and agent traces in SQLite."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = Path(db_path or config.CONVERSATIONS_DB_PATH)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS threads (
                    thread_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    thread_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    passages_json TEXT NOT NULL DEFAULT '[]',
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (thread_id) REFERENCES threads(thread_id) ON DELETE CASCADE
                )
                """
            )
            conn.commit()

    def create_thread(self, title: str = "New Chat", thread_id: str | None = None) -> str:
        tid = thread_id or str(uuid.uuid4())[:8]
        now = _now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO threads (thread_id, title, created_at, updated_at)
                VALUES (?, ?, ?, ?)
                """,
                (tid, title, now, now),
            )
            conn.commit()
        return tid

    def ensure_thread(self, thread_id: str, title: str = "Book Session") -> str:
        return self.create_thread(title=title, thread_id=thread_id)

    def list_threads(self, limit: int = 25) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT t.thread_id, t.title, t.created_at, t.updated_at,
                       COUNT(m.id) AS message_count
                FROM threads t
                LEFT JOIN messages m ON m.thread_id = t.thread_id
                GROUP BY t.thread_id
                ORDER BY t.updated_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def update_thread_title_if_default(self, thread_id: str, first_question: str) -> None:
        short_title = first_question.strip().replace("\n", " ")[:48]
        if len(first_question.strip()) > 48:
            short_title += "..."
        if not short_title:
            return
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE threads
                SET title = ?, updated_at = ?
                WHERE thread_id = ? AND (title = 'New Chat' OR title = 'Default Session')
                """,
                (short_title, _now_iso(), thread_id),
            )
            conn.commit()

    def append_message(
        self,
        thread_id: str,
        role: str,
        content: str,
        passages: list[RetrievedPassage] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.ensure_thread(thread_id)
        serialized_passages = json.dumps(
            [asdict(p) for p in (passages or [])],
            ensure_ascii=False,
        )
        serialized_meta = json.dumps(metadata or {}, ensure_ascii=False)
        now = _now_iso()

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO messages (thread_id, role, content, passages_json, metadata_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (thread_id, role, content, serialized_passages, serialized_meta, now),
            )
            conn.execute(
                "UPDATE threads SET updated_at = ? WHERE thread_id = ?",
                (now, thread_id),
            )
            conn.commit()

        if role == "user":
            self.update_thread_title_if_default(thread_id, content)

    def get_messages(self, thread_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT role, content, passages_json, metadata_json, created_at
                FROM messages
                WHERE thread_id = ?
                ORDER BY id ASC
                """,
                (thread_id,),
            ).fetchall()

        messages: list[dict[str, Any]] = []
        for row in rows:
            raw_passages = json.loads(row["passages_json"] or "[]")
            passages = [
                RetrievedPassage(**item)
                for item in raw_passages
                if isinstance(item, dict)
            ]
            meta = json.loads(row["metadata_json"] or "{}")
            messages.append(
                {
                    "role": row["role"],
                    "content": row["content"],
                    "passages": passages,
                    "created_at": row["created_at"],
                    **meta,
                }
            )
        return messages

    def clear_thread_messages(self, thread_id: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM messages WHERE thread_id = ?", (thread_id,))
            conn.execute(
                "UPDATE threads SET updated_at = ? WHERE thread_id = ?",
                (_now_iso(), thread_id),
            )
            conn.commit()

    def delete_thread(self, thread_id: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM messages WHERE thread_id = ?", (thread_id,))
            conn.execute("DELETE FROM threads WHERE thread_id = ?", (thread_id,))
            conn.commit()
