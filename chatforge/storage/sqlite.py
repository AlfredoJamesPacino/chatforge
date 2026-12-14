"""SQLite-backed conversation store (standard library only)."""

from __future__ import annotations

import json
import os
import sqlite3
import time
from contextlib import contextmanager
from typing import Iterator, List, Optional

from ..core.conversation import Conversation
from .base import ConversationStore


class SQLiteStore(ConversationStore):
    """Persist conversations in a SQLite database.

    Args:
        db_path: Path to the ``.db`` file. Use ``":memory:"`` for an ephemeral
            in-memory database (handy for tests).

    Example:
        >>> store = SQLiteStore(":memory:")
        >>> conv = Conversation(system="hi")
        >>> store.save(conv)
        >>> store.load(conv.id).id == conv.id
        True
    """

    def __init__(self, db_path: str = "chatforge.db") -> None:
        self.db_path = db_path
        self._is_memory = db_path == ":memory:"
        if not self._is_memory:
            parent = os.path.dirname(os.path.abspath(db_path))
            os.makedirs(parent, exist_ok=True)
        # An in-memory database lives only as long as its connection, so keep a
        # single persistent connection for that mode. File mode opens/closes a
        # fresh connection per operation via the context manager below.
        self._init_schema()

    def _new_connection(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        return connection

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Yield a managed connection with correct transaction handling.

        In-memory mode reuses one connection so the schema and rows persist;
        file mode opens and closes a connection per operation to avoid leaks.
        """
        if self._is_memory:
            if not hasattr(self, "_memory_conn"):
                self._memory_conn = self._new_connection()
            conn = self._memory_conn
            try:
                with conn:
                    yield conn
            except Exception:
                raise
        else:
            conn = self._new_connection()
            try:
                with conn:
                    yield conn
            finally:
                conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    id          TEXT PRIMARY KEY,
                    data        TEXT NOT NULL,
                    updated_at  REAL NOT NULL
                )
                """
            )

    def save(self, conversation: Conversation) -> None:
        """Insert or replace a conversation."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO conversations (id, data, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    data = excluded.data,
                    updated_at = excluded.updated_at
                """,
                (
                    conversation.id,
                    json.dumps(conversation.to_dict(), ensure_ascii=False),
                    time.time(),
                ),
            )

    def load(self, conversation_id: str) -> Optional[Conversation]:
        """Load a conversation by id."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT data FROM conversations WHERE id = ?", (conversation_id,)
            ).fetchone()
        if row is None:
            return None
        return Conversation.from_dict(json.loads(row["data"]))

    def list(self) -> List[str]:
        """List all stored conversation ids, most recently updated first."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id FROM conversations ORDER BY updated_at DESC"
            ).fetchall()
        return [row["id"] for row in rows]

    def delete(self, conversation_id: str) -> bool:
        """Delete a conversation; return whether a row was removed."""
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM conversations WHERE id = ?", (conversation_id,)
            )
        return cursor.rowcount > 0
