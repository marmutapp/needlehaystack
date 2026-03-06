"""SQLite-backed store for user-defined custom models.

Custom models supplement (and can override) the built-in static model lists
shipped with each provider.  They are stored in the same database file used
by ResultStore so no extra setup is needed.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS custom_models (
    provider              TEXT NOT NULL,
    model_id              TEXT NOT NULL,
    display_name          TEXT NOT NULL,
    max_context_tokens    INTEGER NOT NULL,
    supports_system_prompt INTEGER NOT NULL DEFAULT 1,
    cost_per_1m_prompt    REAL NOT NULL DEFAULT 0.0,
    cost_per_1m_completion REAL NOT NULL DEFAULT 0.0,
    created_at            TEXT NOT NULL DEFAULT (datetime('now')),
    PRIMARY KEY (provider, model_id)
);
"""

_VALID_PROVIDERS = {
    "anthropic", "openai", "google", "mistral", "cohere", "groq", "ollama"
}


def _db_path() -> Path:
    data_dir = Path(os.environ.get("HAYSTACKBENCH_DATA_DIR", Path.home() / ".haystackbench"))
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir / "haystackbench.db"


class CustomModelStore:
    """Persistent store for user-defined custom models.

    Uses the same SQLite database as ResultStore (``haystackbench.db``).
    """

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self._db_path = str(db_path or _db_path())
        self._initialised = False

    async def _ensure_init(self) -> None:
        if self._initialised:
            return
        await self.init_db()

    async def init_db(self) -> None:
        try:
            import aiosqlite
        except ImportError:
            logger.warning("aiosqlite not installed — custom model persistence disabled")
            return
        async with aiosqlite.connect(self._db_path) as db:
            await db.execute(_CREATE_TABLE)
            await db.commit()
        self._initialised = True

    # ── Write ──────────────────────────────────────────────────────────────────

    async def add_model(
        self,
        provider: str,
        model_id: str,
        display_name: str,
        max_context_tokens: int,
        supports_system_prompt: bool = True,
        cost_per_1m_prompt: float = 0.0,
        cost_per_1m_completion: float = 0.0,
    ) -> dict:
        """Insert or replace a custom model record."""
        if provider not in _VALID_PROVIDERS:
            raise ValueError(
                f"Unknown provider '{provider}'. "
                f"Valid providers: {', '.join(sorted(_VALID_PROVIDERS))}"
            )
        if not model_id.strip():
            raise ValueError("model_id must not be empty")
        if max_context_tokens < 256:
            raise ValueError("max_context_tokens must be at least 256")

        await self._ensure_init()
        try:
            import aiosqlite
        except ImportError:
            raise RuntimeError("aiosqlite not installed")

        async with aiosqlite.connect(self._db_path) as db:
            await db.execute(
                """
                INSERT INTO custom_models
                    (provider, model_id, display_name, max_context_tokens,
                     supports_system_prompt, cost_per_1m_prompt, cost_per_1m_completion)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(provider, model_id) DO UPDATE SET
                    display_name          = excluded.display_name,
                    max_context_tokens    = excluded.max_context_tokens,
                    supports_system_prompt= excluded.supports_system_prompt,
                    cost_per_1m_prompt    = excluded.cost_per_1m_prompt,
                    cost_per_1m_completion= excluded.cost_per_1m_completion
                """,
                (
                    provider, model_id, display_name, max_context_tokens,
                    int(supports_system_prompt), cost_per_1m_prompt, cost_per_1m_completion,
                ),
            )
            await db.commit()

        return {
            "provider": provider,
            "model_id": model_id,
            "display_name": display_name,
            "max_context_tokens": max_context_tokens,
            "supports_system_prompt": supports_system_prompt,
            "cost_per_1m_prompt": cost_per_1m_prompt,
            "cost_per_1m_completion": cost_per_1m_completion,
        }

    async def delete_model(self, provider: str, model_id: str) -> bool:
        """Delete a custom model. Returns True if a row was deleted."""
        await self._ensure_init()
        try:
            import aiosqlite
        except ImportError:
            raise RuntimeError("aiosqlite not installed")

        async with aiosqlite.connect(self._db_path) as db:
            cursor = await db.execute(
                "DELETE FROM custom_models WHERE provider = ? AND model_id = ?",
                (provider, model_id),
            )
            await db.commit()
            return cursor.rowcount > 0

    # ── Read ───────────────────────────────────────────────────────────────────

    async def list_models(self, provider: Optional[str] = None) -> list[dict]:
        """Return all custom models, optionally filtered by provider."""
        await self._ensure_init()
        try:
            import aiosqlite
        except ImportError:
            return []

        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = aiosqlite.Row
            if provider:
                cursor = await db.execute(
                    "SELECT * FROM custom_models WHERE provider = ? ORDER BY model_id",
                    (provider,),
                )
            else:
                cursor = await db.execute(
                    "SELECT * FROM custom_models ORDER BY provider, model_id"
                )
            rows = await cursor.fetchall()
        return [dict(r) for r in rows]

    async def context_window_map(self) -> dict[str, dict[str, int]]:
        """Return {provider: {model_id: max_context_tokens}} for all custom models.

        Used by the runner's cost estimator to include custom models in
        context-window pre-flight checks.
        """
        rows = await self.list_models()
        result: dict[str, dict[str, int]] = {}
        for r in rows:
            result.setdefault(r["provider"], {})[r["model_id"]] = r["max_context_tokens"]
        return result
