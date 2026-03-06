"""Async test runner for HaystackBench experiments.

The TestRunner orchestrates full experiment execution with:
- Async concurrent API calls (configurable concurrency)
- Checkpoint/resume from SQLite
- Response caching
- Cost estimation
- Live progress callbacks
- Exponential backoff retry logic
"""

from __future__ import annotations

import asyncio
import hashlib
import itertools
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Optional

if TYPE_CHECKING:
    from haystackbench.config.schema import ExperimentConfig, ModelConfig
    from haystackbench.providers.base import BaseProvider, ProviderResponse
    from haystackbench.tasks.base import BaseTask

logger = logging.getLogger(__name__)


class _CellError(Exception):
    """Wraps a provider/evaluation exception and carries partial cell metadata.

    Used so that _run_cell_with_retry can attach the needle/haystack context
    to a failed ResultRecord even when the API call itself never completed.
    """

    def __init__(self, cause: Exception, partial_meta: dict) -> None:
        super().__init__(str(cause))
        self.cause = cause
        self.partial_meta = partial_meta

    def __str__(self) -> str:
        return str(self.cause)


def _is_non_transient(exc: BaseException) -> bool:
    """Return True if the exception is not worth retrying."""
    err_str = str(exc).lower()
    type_name = type(exc).__name__.lower()
    return (
        "invalid_api_key" in err_str
        or "incorrect api key" in err_str
        or "401" in str(exc)
        or "403" in str(exc)
        or "does not exist" in err_str       # model not found
        or "no such model" in err_str
        or "model not found" in err_str
        or "invalid model" in err_str
        or "not supported" in err_str
        or "unsupported parameter" in err_str   # wrong param name for this model
        or "unsupported_parameter" in err_str
        or isinstance(exc, ImportError)
        or "not installed" in err_str
        or "modulenotfounderror" in type_name
        or "importerror" in type_name
        # Context window exceeded — never worth retrying
        or "context_length_exceeded" in err_str   # pre-flight check + OpenAI error code
        or "prompt is too long" in err_str         # Anthropic
        or "maximum context length" in err_str     # OpenAI message text
        or "exceeds the model's context" in err_str
        or "input too long" in err_str             # Gemini / Mistral
        # Gemini content blocked by safety/policy filters — retrying won't help
        or "gemini_blocked" in err_str
        or "finish_reason=safety" in err_str.replace(" ", "").lower()
        or "finish_reason=recitation" in err_str.replace(" ", "").lower()
        or "finish_reason=blocklist" in err_str.replace(" ", "").lower()
        or "finish_reason=prohibited" in err_str.replace(" ", "").lower()
    )


# Cache for static model lists so we don't rebuild them per-cell in estimate_cost()
_MODEL_CONTEXT_CACHE: dict[str, dict[str, int]] = {}


def _get_provider_context_map(provider_name: str) -> dict[str, int]:
    """Return {model_id: max_context_tokens} for a provider without needing credentials.

    Uses a module-level cache so each provider's list_models() is called at most once.
    """
    if provider_name in _MODEL_CONTEXT_CACHE:
        return _MODEL_CONTEXT_CACHE[provider_name]
    try:
        from haystackbench.providers import PROVIDER_REGISTRY
        cls = PROVIDER_REGISTRY.get(provider_name)
        if cls is None:
            _MODEL_CONTEXT_CACHE[provider_name] = {}
            return {}
        result = {m.model_id: m.max_context_tokens for m in cls().list_models()}
        _MODEL_CONTEXT_CACHE[provider_name] = result
        return result
    except Exception:
        _MODEL_CONTEXT_CACHE[provider_name] = {}
        return {}


# ──────────────────────────────────────────────────────────────
# Data classes
# ──────────────────────────────────────────────────────────────

@dataclass
class ExperimentCell:
    """One cell in the experiment grid.

    A cell represents one (context_length, depth, num_needles, trial, model) combination.
    """

    context_length: int
    depth_percent: float
    num_needles: int
    trial_number: int
    model_config: "ModelConfig"
    cell_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])


@dataclass
class ResultRecord:
    """Result for a single experiment cell.

    Attributes:
        experiment_id: Parent experiment UUID.
        cell: The grid cell this result corresponds to.
        score: Correctness score in [0.0, 1.0].
        is_correct: Boolean correctness (score >= 0.5).
        response_text: Raw model response.
        prompt_tokens: Number of tokens in the prompt.
        completion_tokens: Tokens in the model response.
        latency_ms: Time from request to response in milliseconds.
        error: Error message if the cell failed.
        metadata: Task-specific additional data.
    """

    experiment_id: str
    cell: ExperimentCell
    score: float = 0.0
    is_correct: bool = False
    response_text: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: int = 0
    error: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def provider(self) -> str:
        return self.cell.model_config.provider

    @property
    def model(self) -> str:
        return self.cell.model_config.model

    @property
    def context_length(self) -> int:
        return self.cell.context_length

    @property
    def depth_percent(self) -> float:
        return self.cell.depth_percent

    @property
    def num_needles(self) -> int:
        return self.cell.num_needles


@dataclass
class CostEstimate:
    """Pre-run cost estimate for an experiment.

    Attributes:
        total_cells: Number of API calls.
        estimated_prompt_tokens: Total input tokens (approximate).
        estimated_completion_tokens: Total output tokens (approximate).
        estimated_cost_usd: Estimated cost in USD.
        breakdown_by_model: Per-model cost breakdown.
    """

    total_cells: int
    estimated_prompt_tokens: int
    estimated_completion_tokens: int
    estimated_cost_usd: float
    breakdown_by_model: dict[str, float] = field(default_factory=dict)
    # context lengths skipped per model (exceed max_context_tokens), deduplicated
    skipped_by_model: dict[str, list[int]] = field(default_factory=dict)

    def __str__(self) -> str:
        return (
            f"Estimated cost: ${self.estimated_cost_usd:.4f} USD "
            f"({self.total_cells} cells, "
            f"~{self.estimated_prompt_tokens:,} prompt + "
            f"{self.estimated_completion_tokens:,} completion tokens)"
        )


@dataclass
class ProgressEvent:
    """Progress update event emitted during experiment execution."""

    experiment_id: str
    completed_cells: int
    total_cells: int
    current_result: Optional[ResultRecord] = None
    elapsed_seconds: float = 0.0
    estimated_remaining_seconds: Optional[float] = None

    @property
    def completion_percent(self) -> float:
        if self.total_cells == 0:
            return 0.0
        return self.completed_cells / self.total_cells * 100

    @property
    def cells_per_second(self) -> float:
        if self.elapsed_seconds == 0:
            return 0.0
        return self.completed_cells / self.elapsed_seconds


@dataclass
class ExperimentResult:
    """Complete result of running an experiment.

    Attributes:
        experiment_id: UUID for this experiment run.
        config: The experiment configuration.
        results: All individual cell results.
        total_elapsed_seconds: Wall-clock time for the full run.
        total_cost_usd: Approximate actual cost.
    """

    experiment_id: str
    config: "ExperimentConfig"
    results: list[ResultRecord]
    total_elapsed_seconds: float = 0.0
    total_cost_usd: float = 0.0

    @property
    def total_cells(self) -> int:
        return len(self.results)

    @property
    def cells_correct(self) -> int:
        return sum(1 for r in self.results if r.is_correct)

    @property
    def overall_accuracy(self) -> float:
        if not self.results:
            return 0.0
        return self.cells_correct / len(self.results)

    def results_for_model(self, model: str) -> list[ResultRecord]:
        return [r for r in self.results if r.model == model]


# ──────────────────────────────────────────────────────────────
# Cost estimation data (approximate, USD per 1M tokens)
# ──────────────────────────────────────────────────────────────

_COST_PER_1M_TOKENS: dict[str, tuple[float, float]] = {
    # (prompt_cost, completion_cost) per 1M tokens — verified Feb 2026
    # Anthropic — active Claude 4.x
    "claude-opus-4-6": (5.00, 25.00),
    "claude-opus-4-5-20251101": (5.00, 25.00),
    "claude-sonnet-4-6": (3.00, 15.00),
    "claude-sonnet-4-5-20250929": (3.00, 15.00),
    "claude-haiku-4-5-20251001": (1.00, 5.00),
    # Anthropic — legacy Claude 4.x / 3.x
    "claude-sonnet-4-20250514": (3.00, 15.00),
    "claude-opus-4-20250514": (15.00, 75.00),
    "claude-3-7-sonnet-20250219": (3.00, 15.00),
    "claude-3-5-haiku-20241022": (0.80, 4.00),
    "claude-3-5-sonnet-20241022": (3.00, 15.00),
    "claude-3-haiku-20240307": (0.25, 1.25),
    # OpenAI — GPT-5 family (active Feb 2026)
    "gpt-5.2-pro": (21.00, 168.00),
    "gpt-5.2": (1.75, 14.00),
    "gpt-5.1": (1.25, 10.00),
    "gpt-5": (1.25, 10.00),
    "gpt-5-mini": (0.25, 2.00),
    "gpt-5-nano": (0.05, 0.40),
    # OpenAI — legacy (may still be in API)
    "gpt-4.1": (2.00, 8.00),
    "gpt-4o": (2.50, 10.00),
    "o4-mini": (1.10, 4.40),
    "o3": (2.00, 8.00),
    "o3-mini": (1.10, 4.40),
    # Google — Gemini 3.x preview
    "gemini-3.1-pro-preview": (2.00, 12.00),
    "gemini-3-pro-preview": (2.00, 12.00),
    "gemini-3-flash-preview": (0.50, 3.00),
    # Google — Gemini 2.5 GA
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    # Google — Gemini 2.0 (retiring June 2026)
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-2.0-flash-lite": (0.10, 0.40),
    # Mistral (updated pricing Feb 2026)
    "mistral-large-latest": (0.50, 1.50),
    "mistral-medium-latest": (0.40, 2.00),
    "devstral-medium": (0.40, 2.00),
    "codestral-latest": (0.30, 0.90),
    "devstral-small": (0.10, 0.30),
    "mistral-small-latest": (0.06, 0.18),
    "ministral-3b-latest": (0.04, 0.04),
    "magistral-medium-latest": (2.00, 5.00),
    "magistral-small-latest": (0.50, 1.50),
    # Cohere
    "command-a-03-2025": (2.50, 10.00),
    "command-a-reasoning-03-2025": (2.50, 10.00),
    "command-r-plus-08-2024": (2.50, 10.00),
    "command-r-08-2024": (0.15, 0.60),
    "command-r7b-12-2024": (0.0375, 0.15),
    # Groq-hosted (LPU inference)
    "moonshotai/kimi-k2-instruct-0905": (1.00, 3.00),
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "qwen/qwen3-32b": (0.29, 0.59),
    "openai/gpt-oss-120b": (0.15, 0.60),
    "meta-llama/llama-4-maverick-17b-128e-instruct": (0.20, 0.60),
    "openai/gpt-oss-20b": (0.075, 0.30),
    "meta-llama/llama-4-scout-17b-16e-instruct": (0.11, 0.34),
    "llama-3.1-8b-instant": (0.05, 0.08),
}

_DEFAULT_COST = (1.00, 4.00)  # Fallback if model not in table


def _get_model_cost(model: str) -> tuple[float, float]:
    """Get (prompt, completion) cost per 1M tokens for a model."""
    # Try exact match first, then prefix match
    if model in _COST_PER_1M_TOKENS:
        return _COST_PER_1M_TOKENS[model]
    for key in _COST_PER_1M_TOKENS:
        if model.startswith(key) or key.startswith(model):
            return _COST_PER_1M_TOKENS[key]
    return _DEFAULT_COST


# ──────────────────────────────────────────────────────────────
# TestRunner
# ──────────────────────────────────────────────────────────────

class TestRunner:
    """Orchestrates async concurrent experiment execution.

    Args:
        storage: Result storage backend (ResultStore). If None, results are
            kept in memory only.
    """

    def __init__(
        self,
        storage: Optional[object] = None,
    ) -> None:
        self._storage = storage
        self._stop_event: Optional[asyncio.Event] = None

    async def run_experiment(
        self,
        config: "ExperimentConfig",
        providers: dict[str, "BaseProvider"],
        progress_callback: Optional[Callable[[ProgressEvent], None]] = None,
        experiment_id: Optional[str] = None,
    ) -> ExperimentResult:
        """Run a full experiment.

        Args:
            config: Experiment configuration.
            providers: Mapping of provider_name → BaseProvider instance.
            progress_callback: Optional callback invoked after each cell completes.
            experiment_id: Optional existing experiment ID (for resume).

        Returns:
            ExperimentResult with all cell results.
        """
        exp_id = experiment_id or str(uuid.uuid4())
        self._stop_event = asyncio.Event()

        # Persist experiment metadata
        if self._storage:
            await self._storage.save_experiment(exp_id, config)  # type: ignore[attr-defined]

        # Build all cells
        all_cells = list(self._build_cells(config))
        total_cells = len(all_cells)

        # Filter already-completed cells (for resume)
        remaining_cells = all_cells
        if config.resume_from_checkpoint and self._storage:
            completed_ids = await self._storage.get_completed_cell_ids(exp_id)  # type: ignore[attr-defined]
            remaining_cells = [c for c in all_cells if c.cell_id not in completed_ids]
            logger.info(
                "Resuming: %d/%d cells already complete",
                total_cells - len(remaining_cells),
                total_cells,
            )

        # Gather results from existing checkpoint
        existing_results: list[ResultRecord] = []
        if self._storage and config.resume_from_checkpoint:
            existing_results = await self._storage.load_results(exp_id)  # type: ignore[attr-defined]

        # Run remaining cells concurrently
        semaphore = asyncio.Semaphore(config.max_concurrency)
        start_time = time.monotonic()
        completed: list[ResultRecord] = list(existing_results)
        total_cost = sum(self._estimate_cell_cost(c) for c in completed)

        async def run_cell_bounded(cell: ExperimentCell) -> ResultRecord:
            async with semaphore:
                return await self._run_cell_with_retry(
                    config=config,
                    cell=cell,
                    providers=providers,
                    exp_id=exp_id,
                )

        # Create all tasks
        tasks = [asyncio.create_task(run_cell_bounded(cell)) for cell in remaining_cells]

        for coro in asyncio.as_completed(tasks):
            if self._stop_event.is_set():
                for task in tasks:
                    task.cancel()
                break

            result = await coro
            completed.append(result)
            total_cost += self._estimate_cell_cost_from_result(result)

            if progress_callback:
                elapsed = time.monotonic() - start_time
                cells_done = len(completed)
                rate = cells_done / elapsed if elapsed > 0 else 0
                remaining = len(all_cells) - cells_done
                eta = remaining / rate if rate > 0 else None

                event = ProgressEvent(
                    experiment_id=exp_id,
                    completed_cells=cells_done,
                    total_cells=total_cells,
                    current_result=result,
                    elapsed_seconds=elapsed,
                    estimated_remaining_seconds=eta,
                )
                try:
                    progress_callback(event)
                except Exception:
                    pass  # Never let progress callback crash the runner

        elapsed = time.monotonic() - start_time

        # Update experiment status
        if self._storage:
            status = "complete" if not self._stop_event.is_set() else "paused"
            await self._storage.update_experiment_status(  # type: ignore[attr-defined]
                exp_id, status, len(completed)
            )

        return ExperimentResult(
            experiment_id=exp_id,
            config=config,
            results=completed,
            total_elapsed_seconds=elapsed,
            total_cost_usd=total_cost,
        )

    def stop(self) -> None:
        """Signal the runner to stop after the current cell completes."""
        if self._stop_event:
            self._stop_event.set()

    async def estimate_cost(
        self,
        config: "ExperimentConfig",
        extra_context_windows: Optional[dict[str, dict[str, int]]] = None,
    ) -> CostEstimate:
        """Estimate the total cost of running an experiment.

        Args:
            config: Experiment configuration.
            extra_context_windows: Optional ``{provider: {model_id: max_ctx}}``
                mapping of custom-model context windows that supplement the
                static provider lists.  Custom entries override static ones.

        Returns:
            CostEstimate with total and per-model breakdowns.
        """
        cells = list(self._build_cells(config))
        total_prompt_tokens = 0
        total_completion_tokens = 0
        total_cost = 0.0
        valid_cells = 0
        by_model: dict[str, float] = {}
        skipped_by_model: dict[str, set[int]] = {}

        for cell in cells:
            model_key = f"{cell.model_config.provider}/{cell.model_config.model}"

            # Check against advertised context window — skip and record if exceeded.
            # Merge static provider map with any caller-supplied custom entries.
            ctx_map = dict(_get_provider_context_map(cell.model_config.provider))
            if extra_context_windows:
                ctx_map.update(extra_context_windows.get(cell.model_config.provider, {}))
            max_ctx = ctx_map.get(cell.model_config.model)
            if max_ctx is not None and cell.context_length > max_ctx:
                skipped_by_model.setdefault(model_key, set()).add(cell.context_length)
                continue

            valid_cells += 1
            # Estimate prompt tokens: context_length + overhead
            prompt_tokens = cell.context_length + 200  # 200 tokens for instructions
            completion_tokens = cell.model_config.max_tokens
            cost = self._estimate_cell_cost(cell, prompt_tokens, completion_tokens)

            total_prompt_tokens += prompt_tokens
            total_completion_tokens += completion_tokens
            total_cost += cost
            by_model[model_key] = by_model.get(model_key, 0.0) + cost

        # Convert sets → sorted lists for serialisation
        skipped_sorted = {k: sorted(v) for k, v in skipped_by_model.items()}

        return CostEstimate(
            total_cells=valid_cells,
            estimated_prompt_tokens=total_prompt_tokens,
            estimated_completion_tokens=total_completion_tokens,
            estimated_cost_usd=total_cost,
            breakdown_by_model=by_model,
            skipped_by_model=skipped_sorted,
        )

    # ──────────────────────────────────────────────────────────
    # Private: Grid building
    # ──────────────────────────────────────────────────────────

    def _build_cells(self, config: "ExperimentConfig") -> list[ExperimentCell]:
        """Build the full list of experiment cells from config.

        For multi-needle tasks with a depth-independent distribution (uniform,
        bookends), the needle placement is identical across all depth_percent
        values — sweeping depths would repeat the same test.  In that case the
        depth axis is collapsed to a single representative value (0.5) so the
        grid only varies over context lengths.  Single-needle tasks always use
        base_depth directly, so their depth sweep is preserved regardless of
        the distribution setting.
        """
        dist = getattr(config, "depth_distribution", "uniform")
        _depth_independent = dist in {"uniform", "bookends"}

        cells: list[ExperimentCell] = []
        for model_cfg, context_len, num_needles, trial in itertools.product(
            config.models,
            config.context_lengths,
            config.num_needles,
            range(1, config.trials_per_cell + 1),
        ):
            # Collapse depth sweep when it would produce identical tests.
            if num_needles > 1 and _depth_independent:
                depth_values = [0.5]
            else:
                depth_values = config.depth_percents

            for depth in depth_values:
                # Stable cell ID based on content (for resume deduplication)
                cell_id = hashlib.sha256(
                    f"{model_cfg.provider}:{model_cfg.model}:{context_len}:{depth}:{num_needles}:{trial}".encode()
                ).hexdigest()[:16]

                cells.append(ExperimentCell(
                    context_length=context_len,
                    depth_percent=depth,
                    num_needles=num_needles,
                    trial_number=trial,
                    model_config=model_cfg,
                    cell_id=cell_id,
                ))
        return cells

    # ──────────────────────────────────────────────────────────
    # Private: Cell execution
    # ──────────────────────────────────────────────────────────

    async def _run_cell_with_retry(
        self,
        config: "ExperimentConfig",
        cell: ExperimentCell,
        providers: dict[str, "BaseProvider"],
        exp_id: str,
    ) -> ResultRecord:
        """Run a single cell with exponential backoff retry."""
        last_error: Optional[Exception] = None
        last_partial_meta: dict = {}

        for attempt in range(config.retry_attempts + 1):
            if attempt > 0:
                wait_time = min(2 ** attempt, 60)
                logger.warning(
                    "Retry %d/%d for cell %s (waiting %ds)",
                    attempt, config.retry_attempts, cell.cell_id, wait_time,
                )
                await asyncio.sleep(wait_time)

            try:
                result = await self._run_cell(config, cell, providers, exp_id)
                if self._storage:
                    await self._storage.save_result(result)  # type: ignore[attr-defined]
                return result
            except _CellError as e:
                last_error = e.cause
                last_partial_meta = e.partial_meta
                if _is_non_transient(e.cause):
                    break
            except asyncio.TimeoutError:
                last_error = TimeoutError(
                    f"Cell timed out after {config.timeout_seconds}s"
                )
            except Exception as e:
                # Error before partial_meta was built (e.g. provider not found)
                last_error = e
                if _is_non_transient(e):
                    break

        # All retries exhausted
        logger.error("Cell %s failed after %d attempts: %s", cell.cell_id, config.retry_attempts + 1, last_error)
        result = ResultRecord(
            experiment_id=exp_id,
            cell=cell,
            score=0.0,
            is_correct=False,
            error=str(last_error),
            metadata=last_partial_meta,
        )
        if self._storage:
            await self._storage.save_result(result)  # type: ignore[attr-defined]
        return result

    async def _run_cell(
        self,
        config: "ExperimentConfig",
        cell: ExperimentCell,
        providers: dict[str, "BaseProvider"],
        exp_id: str,
    ) -> ResultRecord:
        """Execute a single experiment cell (no retry logic here)."""
        from haystackbench.core.evaluator import Evaluator
        from haystackbench.core.haystack import HaystackBuilder
        from haystackbench.core.injector import Injector
        from haystackbench.core.needle import NeedleFactory
        from haystackbench.tasks import get_task

        provider = providers.get(cell.model_config.provider)
        if provider is None:
            raise ValueError(
                f"No provider configured for '{cell.model_config.provider}'. "
                f"Available: {list(providers.keys())}"
            )

        # Pre-flight: skip cells that exceed the model's advertised context window.
        # list_models() returns a static list (no I/O) so this is cheap.
        _known = {m.model_id: m for m in provider.list_models()}
        _minfo = _known.get(cell.model_config.model)
        if _minfo is not None and cell.context_length > _minfo.max_context_tokens:
            raise ValueError(
                f"context_length_exceeded: requested {cell.context_length:,} tokens but "
                f"{cell.model_config.model} supports at most {_minfo.max_context_tokens:,} tokens. "
                "Cell skipped — reduce context_lengths or choose a model with a larger context window."
            )

        # Build components
        # Seed needle generation from (experiment, model, trial) so the SAME needle
        # is used across all (context_length × depth_percent) cells for a given trial.
        # This is the correct NIAH methodology: hold the needle constant, vary the haystack.
        needle_seed = int(hashlib.sha256(
            f"{exp_id}:{cell.model_config.provider}:{cell.model_config.model}:{cell.trial_number}".encode()
        ).hexdigest(), 16) % (2 ** 31)
        needle_factory = NeedleFactory(seed=needle_seed)
        haystack_builder = HaystackBuilder()
        injector = Injector()
        evaluator = Evaluator(
            judge_provider=config.scoring.judge_provider,
            judge_model=config.scoring.judge_model or "claude-haiku-4-5-20251001",
        )

        # Get task handler
        task = get_task(config.task_type, config)

        # Generate needles — use the user-defined library when present,
        # otherwise fall back to synthetic generation via the factory.
        if config.custom_needles:
            from haystackbench.core.needle import Needle as _Needle
            pool = config.custom_needles
            start = needle_seed % len(pool)
            selected_specs = [pool[(start + i) % len(pool)] for i in range(cell.num_needles)]
            needles = [
                _Needle(
                    text=spec.needle_text,
                    entity="",
                    attribute="",
                    value=spec.expected_answer,
                    question=spec.question,
                )
                for spec in selected_specs
            ]
            expected = needles[0].value if cell.num_needles == 1 else [n.value for n in needles]
        else:
            needles, expected = task.generate_needles(needle_factory, cell.num_needles)

        # Build haystack
        haystack = haystack_builder.build(
            target_tokens=cell.context_length,
            source=config.haystack_config.source,
            language=config.haystack_config.language,
            padding_strategy=config.haystack_config.padding_strategy,
        )

        # Compute injection depths
        depths = task.compute_depths(injector, cell.num_needles, cell.depth_percent)

        # Inject needles
        document = injector.inject_multiple(
            haystack=haystack,
            needles=needles,
            depths=depths,
            target_tokens=cell.context_length,
        )

        # Build prompt
        prompt = task.build_prompt(document, needles)
        system_prompt = task.build_system_prompt()

        # Build partial metadata NOW (before the API call) so that it survives
        # a provider failure and can be attached to an error ResultRecord.
        needle_texts = [n.text for n in needles]
        expected_str = expected if isinstance(expected, str) else ", ".join(str(e) for e in expected)
        injection_depths = [f"{pt.actual_depth:.0%}" for pt in document.injection_points]
        _parts = prompt.split("</document>\n\n", 1)
        question_text = _parts[1] if len(_parts) > 1 else ""
        # Cap the stored haystack text just past the deepest injection point so
        # that all needle sentences are always visible in the UI, regardless of
        # context length.  A fixed 300K-char cap previously cut off needles placed
        # deep in large-context documents (e.g. 8 uniform needles at 200K tokens:
        # last needle is at ~95% depth ≈ 860K chars, but the cap was only 300K).
        # Hard ceiling of 2M chars to avoid extremely large SQLite blobs.
        if document.injection_points:
            last_needle_end = max(
                p.char_position + len(p.needle_text)
                for p in document.injection_points
            )
            _haystack_cap = min(last_needle_end + 2_000, 5_000_000)
        else:
            _haystack_cap = 300_000
        partial_meta: dict = {
            "needle_texts": needle_texts,
            "expected_answer": expected_str,
            "actual_depths": injection_depths,
            "question": question_text,
            "haystack_text": document.text[:_haystack_cap],
        }

        # Everything from here on can fail — wrap so partial_meta is preserved.
        try:
            # Call provider
            start = time.monotonic()
            response = await asyncio.wait_for(
                provider.complete(
                    prompt=prompt,
                    model=cell.model_config.model,
                    max_tokens=cell.model_config.max_tokens,
                    temperature=cell.model_config.temperature,
                    system_prompt=system_prompt,
                ),
                timeout=config.timeout_seconds,
            )
            latency_ms = int((time.monotonic() - start) * 1000)

            # Treat an empty model response as an error — it means either the
            # model refused, was filtered, or returned no usable content.
            if not response.content:
                raise ValueError(
                    f"Model returned empty response "
                    f"(model={cell.model_config.model}, provider={cell.model_config.provider}). "
                    "This may indicate content filtering or an unsupported model."
                )

            # Evaluate
            scoring_method = config.scoring.method
            if scoring_method == "auto":
                scoring_method = task.default_scoring_method

            eval_result = await task.evaluate_response(
                response=response.content,
                expected=expected,
                evaluator=evaluator,
                provider=provider,
                method=scoring_method,
            )

        except Exception as e:
            raise _CellError(e, partial_meta) from e

        return ResultRecord(
            experiment_id=exp_id,
            cell=cell,
            score=eval_result.score,
            is_correct=eval_result.is_correct,
            response_text=response.content,
            prompt_tokens=response.prompt_tokens,
            completion_tokens=response.completion_tokens,
            latency_ms=latency_ms,
            metadata={
                **partial_meta,
                "evaluation_explanation": eval_result.explanation,
            },
        )

    # ──────────────────────────────────────────────────────────
    # Private: Cost estimation helpers
    # ──────────────────────────────────────────────────────────

    def _estimate_cell_cost(
        self,
        cell: ExperimentCell,
        prompt_tokens: Optional[int] = None,
        completion_tokens: Optional[int] = None,
    ) -> float:
        prompt_tok = prompt_tokens or (cell.context_length + 200)
        completion_tok = completion_tokens or 512
        prompt_cost, completion_cost = _get_model_cost(cell.model_config.model)
        return (prompt_tok * prompt_cost + completion_tok * completion_cost) / 1_000_000

    def _estimate_cell_cost_from_result(self, result: ResultRecord) -> float:
        # Failed cells (error set, no tokens used) contribute $0
        if result.error and result.prompt_tokens == 0:
            return 0.0
        if result.prompt_tokens == 0:
            return self._estimate_cell_cost(result.cell)
        prompt_cost, completion_cost = _get_model_cost(result.model)
        return (
            result.prompt_tokens * prompt_cost
            + result.completion_tokens * completion_cost
        ) / 1_000_000
