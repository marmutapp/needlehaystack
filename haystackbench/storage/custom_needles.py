"""SQLite-backed storage for user-defined needles."""
from __future__ import annotations
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

try:
    import aiosqlite
    _AIOSQLITE_AVAILABLE = True
except ImportError:
    _AIOSQLITE_AVAILABLE = False

logger = logging.getLogger(__name__)

_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS custom_needles (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT NOT NULL DEFAULT '',
    needle_text TEXT NOT NULL,
    expected_answer TEXT NOT NULL,
    question    TEXT NOT NULL DEFAULT '',
    created_at  TEXT NOT NULL
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class CustomNeedleStore:
    """Async SQLite storage for the user-defined needle library.

    Shares the same database file as :class:`ResultStore` and
    :class:`CustomModelStore`.
    """

    def __init__(self, db_path: Optional[Path] = None) -> None:
        if not _AIOSQLITE_AVAILABLE:
            raise ImportError("aiosqlite not installed. Run: pip install aiosqlite")
        if db_path is None:
            import os
            from pathlib import Path as _Path
            data_dir = _Path(
                os.environ.get("HAYSTACKBENCH_DATA_DIR", "~/.haystackbench")
            ).expanduser()
            data_dir.mkdir(parents=True, exist_ok=True)
            db_path = data_dir / "haystackbench.db"
        self.db_path = db_path
        self._initialized = False

    async def init_db(self) -> None:
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(_CREATE_TABLE)
            await db.commit()
        self._initialized = True

    async def _ensure_init(self) -> None:
        if not self._initialized:
            await self.init_db()

    async def add_needle(
        self,
        needle_text: str,
        expected_answer: str,
        name: str = "",
        question: str = "",
    ) -> dict[str, Any]:
        """Insert a new custom needle. Returns the created record."""
        await self._ensure_init()
        now = _now()
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                "INSERT INTO custom_needles (name, needle_text, expected_answer, question, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (name, needle_text, expected_answer, question, now),
            )
            row_id = cursor.lastrowid
            await db.commit()
        return {
            "id": row_id,
            "name": name,
            "needle_text": needle_text,
            "expected_answer": expected_answer,
            "question": question,
            "created_at": now,
        }

    async def update_needle(
        self,
        needle_id: int,
        needle_text: str,
        expected_answer: str,
        name: str = "",
        question: str = "",
    ) -> bool:
        """Update an existing needle. Returns True if a row was found."""
        await self._ensure_init()
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                "UPDATE custom_needles "
                "SET name=?, needle_text=?, expected_answer=?, question=? "
                "WHERE id=?",
                (name, needle_text, expected_answer, question, needle_id),
            )
            await db.commit()
            return cursor.rowcount > 0

    async def delete_needle(self, needle_id: int) -> bool:
        """Delete a needle by ID. Returns True if found and deleted."""
        await self._ensure_init()
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                "DELETE FROM custom_needles WHERE id = ?", (needle_id,)
            )
            await db.commit()
            return cursor.rowcount > 0

    async def list_needles(self) -> list[dict[str, Any]]:
        """Return all custom needles ordered by creation time."""
        await self._ensure_init()
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                "SELECT * FROM custom_needles ORDER BY created_at DESC"
            ) as cursor:
                rows = await cursor.fetchall()
                return [dict(r) for r in rows]

    async def get_needles_by_ids(self, ids: list[int]) -> list[dict[str, Any]]:
        """Return needles matching the given IDs, preserving order."""
        if not ids:
            return []
        await self._ensure_init()
        placeholders = ",".join("?" * len(ids))
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                f"SELECT * FROM custom_needles WHERE id IN ({placeholders})", ids
            ) as cursor:
                rows = await cursor.fetchall()
                row_map = {r["id"]: dict(r) for r in rows}
                # Preserve the caller's ordering
                return [row_map[i] for i in ids if i in row_map]
