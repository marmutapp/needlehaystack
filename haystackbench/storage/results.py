"""SQLite-backed result storage for HaystackBench experiments.

All experiment data is persisted locally in a SQLite database.
No data is sent to external services.
"""
from __future__ import annotations
import json
import logging
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

try:
    import aiosqlite
    _AIOSQLITE_AVAILABLE = True
except ImportError:
    _AIOSQLITE_AVAILABLE = False

if TYPE_CHECKING:
    from haystackbench.config.schema import ExperimentConfig
    from haystackbench.core.runner import ResultRecord

logger = logging.getLogger(__name__)

_CREATE_EXPERIMENTS_TABLE = """
CREATE TABLE IF NOT EXISTS experiments (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    config_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    total_cells INTEGER DEFAULT 0,
    completed_cells INTEGER DEFAULT 0,
    accuracy REAL,
    cells_correct INTEGER,
    elapsed_seconds REAL,
    cost_usd REAL
);
"""

# Columns added after initial release — applied via ALTER TABLE so existing DBs upgrade cleanly
_EXPERIMENTS_MIGRATIONS = [
    "ALTER TABLE experiments ADD COLUMN accuracy REAL",
    "ALTER TABLE experiments ADD COLUMN cells_correct INTEGER",
    "ALTER TABLE experiments ADD COLUMN elapsed_seconds REAL",
    "ALTER TABLE experiments ADD COLUMN cost_usd REAL",
]

_CREATE_RESULTS_TABLE = """
CREATE TABLE IF NOT EXISTS results (
    id TEXT PRIMARY KEY,
    experiment_id TEXT NOT NULL REFERENCES experiments(id),
    cell_id TEXT NOT NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    task_type TEXT NOT NULL,
    context_length INTEGER NOT NULL,
    depth_percent REAL NOT NULL,
    num_needles INTEGER DEFAULT 1,
    trial_number INTEGER DEFAULT 1,
    prompt_tokens INTEGER DEFAULT 0,
    completion_tokens INTEGER DEFAULT 0,
    latency_ms INTEGER DEFAULT 0,
    score REAL DEFAULT 0.0,
    is_correct INTEGER DEFAULT 0,
    response_text TEXT DEFAULT '',
    error TEXT,
    metadata_json TEXT DEFAULT '{}',
    created_at TEXT NOT NULL
);
"""

_CREATE_CACHE_TABLE = """
CREATE TABLE IF NOT EXISTS response_cache (
    cache_key TEXT PRIMARY KEY,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    content TEXT NOT NULL,
    prompt_tokens INTEGER DEFAULT 0,
    completion_tokens INTEGER DEFAULT 0,
    created_at TEXT NOT NULL
);
"""

_CREATE_INDEXES = [
    "CREATE INDEX IF NOT EXISTS idx_results_experiment ON results(experiment_id);",
    "CREATE INDEX IF NOT EXISTS idx_results_model ON results(model);",
    "CREATE INDEX IF NOT EXISTS idx_results_cell ON results(experiment_id, cell_id);",
]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _get_default_db_path() -> Path:
    data_dir = Path(os.environ.get("HAYSTACKBENCH_DATA_DIR", "~/.haystackbench")).expanduser()
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir / "haystackbench.db"


class ResultStore:
    """Async SQLite storage for experiments and results.

    Args:
        db_path: Path to the SQLite database file. Defaults to ~/.haystackbench/haystackbench.db
    """

    def __init__(self, db_path: Optional[Path] = None) -> None:
        if not _AIOSQLITE_AVAILABLE:
            raise ImportError(
                "aiosqlite not installed. Run: pip install aiosqlite"
            )
        self.db_path = db_path or _get_default_db_path()
        self._initialized = False

    async def init_db(self) -> None:
        """Create tables and indexes if they don't exist."""
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(_CREATE_EXPERIMENTS_TABLE)
            await db.execute(_CREATE_RESULTS_TABLE)
            await db.execute(_CREATE_CACHE_TABLE)
            for idx_sql in _CREATE_INDEXES:
                await db.execute(idx_sql)
            # Apply migrations for columns added after initial release.
            # Each ALTER is wrapped in try/except so it's safe to run on an
            # existing DB (SQLite raises OperationalError if the column already exists).
            for migration in _EXPERIMENTS_MIGRATIONS:
                try:
                    await db.execute(migration)
                except Exception:
                    pass  # Column already exists
            await db.commit()
        self._initialized = True
        logger.debug("Database initialized at %s", self.db_path)

    async def _ensure_init(self) -> None:
        if not self._initialized:
            await self.init_db()

    async def save_experiment(
        self,
        experiment_id: str,
        config: "ExperimentConfig",
    ) -> str:
        """Persist a new experiment record.

        Args:
            experiment_id: UUID for this experiment.
            config: Experiment configuration.

        Returns:
            The experiment_id.
        """
        await self._ensure_init()
        config_json = config.model_dump_json()
        total_cells = config.total_cells
        now = _now()

        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """INSERT OR REPLACE INTO experiments
                   (id, name, config_json, status, created_at, updated_at, total_cells, completed_cells)
                   VALUES (?, ?, ?, 'running', ?, ?, ?, 0)""",
                (experiment_id, config.name, config_json, now, now, total_cells),
            )
            await db.commit()
        return experiment_id

    async def save_result(self, result: "ResultRecord") -> None:
        """Persist a single cell result.

        Args:
            result: ResultRecord from the runner.
        """
        await self._ensure_init()
        result_id = str(uuid.uuid4())
        cell = result.cell
        config = result.metadata or {}

        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """INSERT OR REPLACE INTO results
                   (id, experiment_id, cell_id, provider, model, task_type,
                    context_length, depth_percent, num_needles, trial_number,
                    prompt_tokens, completion_tokens, latency_ms,
                    score, is_correct, response_text, error, metadata_json, created_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    result_id,
                    result.experiment_id,
                    cell.cell_id,
                    cell.model_config.provider,
                    cell.model_config.model,
                    "unknown",  # Task type set from config; stored in experiment
                    cell.context_length,
                    cell.depth_percent,
                    cell.num_needles,
                    cell.trial_number,
                    result.prompt_tokens,
                    result.completion_tokens,
                    result.latency_ms,
                    result.score,
                    1 if result.is_correct else 0,
                    result.response_text[:10000],  # Truncate very long responses
                    result.error,
                    json.dumps(config),
                    _now(),
                ),
            )
            await db.commit()

    async def load_results(self, experiment_id: str) -> list[dict[str, Any]]:
        """Load all results for an experiment.

        Args:
            experiment_id: The experiment UUID.

        Returns:
            List of result dicts.
        """
        await self._ensure_init()
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                "SELECT * FROM results WHERE experiment_id = ? ORDER BY created_at",
                (experiment_id,),
            ) as cursor:
                rows = await cursor.fetchall()
                return [dict(row) for row in rows]

    async def get_completed_cell_ids(self, experiment_id: str) -> set[str]:
        """Get set of cell_ids that have already been completed for an experiment."""
        await self._ensure_init()
        async with aiosqlite.connect(self.db_path) as db:
            async with db.execute(
                "SELECT cell_id FROM results WHERE experiment_id = ? AND error IS NULL",
                (experiment_id,),
            ) as cursor:
                rows = await cursor.fetchall()
                return {row[0] for row in rows}

    async def update_experiment_status(
        self, experiment_id: str, status: str, completed_cells: int
    ) -> None:
        """Update the status and progress of an experiment."""
        await self._ensure_init()
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                "UPDATE experiments SET status=?, completed_cells=?, updated_at=? WHERE id=?",
                (status, completed_cells, _now(), experiment_id),
            )
            await db.commit()

    async def update_experiment_summary(
        self,
        experiment_id: str,
        accuracy: float,
        cells_correct: int,
        elapsed_seconds: float,
        cost_usd: float,
        total_cells: Optional[int] = None,
    ) -> None:
        """Persist final summary metrics once an experiment finishes."""
        await self._ensure_init()
        async with aiosqlite.connect(self.db_path) as db:
            if total_cells is not None:
                await db.execute(
                    """UPDATE experiments
                       SET accuracy=?, cells_correct=?, elapsed_seconds=?, cost_usd=?,
                           total_cells=?, updated_at=?
                       WHERE id=?""",
                    (accuracy, cells_correct, elapsed_seconds, cost_usd,
                     total_cells, _now(), experiment_id),
                )
            else:
                await db.execute(
                    """UPDATE experiments
                       SET accuracy=?, cells_correct=?, elapsed_seconds=?, cost_usd=?, updated_at=?
                       WHERE id=?""",
                    (accuracy, cells_correct, elapsed_seconds, cost_usd, _now(), experiment_id),
                )
            await db.commit()

    async def list_experiments(self) -> list[dict[str, Any]]:
        """List all experiments with summary info."""
        await self._ensure_init()
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                "SELECT id, name, status, created_at, updated_at, total_cells, completed_cells "
                "FROM experiments ORDER BY created_at DESC"
            ) as cursor:
                rows = await cursor.fetchall()
                return [dict(row) for row in rows]

    async def load_experiment(self, experiment_id: str) -> Optional[dict[str, Any]]:
        """Load a single experiment record by ID."""
        await self._ensure_init()
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                "SELECT * FROM experiments WHERE id = ?", (experiment_id,)
            ) as cursor:
                row = await cursor.fetchone()
                return dict(row) if row else None

    async def delete_experiment(self, experiment_id: str) -> None:
        """Delete an experiment and all its results."""
        await self._ensure_init()
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("DELETE FROM results WHERE experiment_id = ?", (experiment_id,))
            await db.execute("DELETE FROM experiments WHERE id = ?", (experiment_id,))
            await db.commit()
