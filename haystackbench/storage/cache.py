"""Response caching to avoid re-running identical cells."""
from __future__ import annotations
import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from haystackbench.providers.base import ProviderResponse

try:
    import aiosqlite
    _AIOSQLITE_AVAILABLE = True
except ImportError:
    _AIOSQLITE_AVAILABLE = False

logger = logging.getLogger(__name__)


class ResponseCache:
    """SQLite-backed cache for LLM responses.

    Caches (provider, model, prompt_hash) → response to avoid redundant API calls.
    Cache entries never expire by default (they're deterministic).

    Args:
        db_path: Path to the SQLite database (shared with ResultStore).
    """

    def __init__(self, db_path: Optional[Path] = None) -> None:
        if db_path is None:
            from haystackbench.storage.results import _get_default_db_path
            db_path = _get_default_db_path()
        self.db_path = db_path
        self._initialized = False

    async def _ensure_init(self) -> None:
        if self._initialized:
            return
        if not _AIOSQLITE_AVAILABLE:
            raise ImportError("aiosqlite not installed. Run: pip install aiosqlite")
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("""
                CREATE TABLE IF NOT EXISTS response_cache (
                    cache_key TEXT PRIMARY KEY,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    content TEXT NOT NULL,
                    prompt_tokens INTEGER DEFAULT 0,
                    completion_tokens INTEGER DEFAULT 0,
                    created_at TEXT NOT NULL
                )
            """)
            await db.commit()
        self._initialized = True

    def make_key(self, provider: str, model: str, prompt: str) -> str:
        """Generate a deterministic cache key.

        Args:
            provider: Provider name.
            model: Model identifier.
            prompt: Full prompt text.

        Returns:
            SHA-256 hex digest cache key.
        """
        content = f"{provider}:{model}:{prompt}"
        return hashlib.sha256(content.encode("utf-8")).hexdigest()

    async def get(self, cache_key: str) -> Optional["ProviderResponse"]:
        """Look up a cached response.

        Args:
            cache_key: Key from make_key().

        Returns:
            ProviderResponse if cached, None otherwise.
        """
        await self._ensure_init()
        async with aiosqlite.connect(self.db_path) as db:
            async with db.execute(
                "SELECT content, prompt_tokens, completion_tokens, model, provider "
                "FROM response_cache WHERE cache_key = ?",
                (cache_key,),
            ) as cursor:
                row = await cursor.fetchone()
                if row is None:
                    return None
                from haystackbench.providers.base import ProviderResponse
                content, pt, ct, model, provider = row
                return ProviderResponse(
                    content=content,
                    prompt_tokens=pt,
                    completion_tokens=ct,
                    model=model,
                    provider=provider,
                )

    async def set(self, cache_key: str, response: "ProviderResponse") -> None:
        """Store a response in the cache.

        Args:
            cache_key: Key from make_key().
            response: The provider response to cache.
        """
        await self._ensure_init()
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """INSERT OR REPLACE INTO response_cache
                   (cache_key, provider, model, content, prompt_tokens, completion_tokens, created_at)
                   VALUES (?,?,?,?,?,?,?)""",
                (
                    cache_key,
                    response.provider,
                    response.model,
                    response.content,
                    response.prompt_tokens,
                    response.completion_tokens,
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            await db.commit()

    async def clear(self) -> int:
        """Clear all cached responses.

        Returns:
            Number of entries deleted.
        """
        await self._ensure_init()
        async with aiosqlite.connect(self.db_path) as db:
            async with db.execute("SELECT COUNT(*) FROM response_cache") as cursor:
                row = await cursor.fetchone()
                count = row[0] if row else 0
            await db.execute("DELETE FROM response_cache")
            await db.commit()
        logger.info("Cleared %d cached responses", count)
        return count

    async def size(self) -> int:
        """Return the number of cached entries."""
        await self._ensure_init()
        async with aiosqlite.connect(self.db_path) as db:
            async with db.execute("SELECT COUNT(*) FROM response_cache") as cursor:
                row = await cursor.fetchone()
                return row[0] if row else 0
