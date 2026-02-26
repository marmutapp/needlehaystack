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
        cache: Response cache backend. If None, no caching.
    """

    def __init__(
        self,
        storage: Optional[object] = None,
        cache: Optional[object] = None,
    ) -> None:
        self._storage = storage
        self._cache = cache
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

    async def estimate_cost(self, config: "ExperimentConfig") -> CostEstimate:
        """Estimate the total cost of running an experiment.

        Args:
            config: Experiment configuration.

        Returns:
            CostEstimate with total and per-model breakdowns.
        """
        cells = list(self._build_cells(config))
        total_prompt_tokens = 0
        total_completion_tokens = 0
        total_cost = 0.0
        by_model: dict[str, float] = {}

        for cell in cells:
            # Estimate prompt tokens: context_length + overhead
            prompt_tokens = cell.context_length + 200  # 200 tokens for instructions
            completion_tokens = cell.model_config.max_tokens
            cost = self._estimate_cell_cost(cell, prompt_tokens, completion_tokens)

            total_prompt_tokens += prompt_tokens
            total_completion_tokens += completion_tokens
            total_cost += cost

            model_key = f"{cell.model_config.provider}/{cell.model_config.model}"
            by_model[model_key] = by_model.get(model_key, 0.0) + cost

        return CostEstimate(
            total_cells=len(cells),
            estimated_prompt_tokens=total_prompt_tokens,
            estimated_completion_tokens=total_completion_tokens,
            estimated_cost_usd=total_cost,
            breakdown_by_model=by_model,
        )

    # ──────────────────────────────────────────────────────────
    # Private: Grid building
    # ──────────────────────────────────────────────────────────

    def _build_cells(self, config: "ExperimentConfig") -> list[ExperimentCell]:
        """Build the full list of experiment cells from config."""
        cells: list[ExperimentCell] = []
        for model_cfg, context_len, depth, num_needles, trial in itertools.product(
            config.models,
            config.context_lengths,
            config.depth_percents,
            config.num_needles,
            range(1, config.trials_per_cell + 1),
        ):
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
            except asyncio.TimeoutError:
                last_error = TimeoutError(
                    f"Cell timed out after {config.timeout_seconds}s"
                )
            except Exception as e:
                last_error = e
                # Don't retry on non-transient errors
                err_str = str(e).lower()
                if (
                    "invalid_api_key" in err_str
                    or "401" in str(e)
                    or isinstance(e, ImportError)
                    or "not installed" in err_str
                    or "modulenotfounderror" in type(e).__name__.lower()
                ):
                    break

        # All retries exhausted
        logger.error("Cell %s failed after %d attempts: %s", cell.cell_id, config.retry_attempts + 1, last_error)
        result = ResultRecord(
            experiment_id=exp_id,
            cell=cell,
            score=0.0,
            is_correct=False,
            error=str(last_error),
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

        # Build components
        needle_factory = NeedleFactory()
        haystack_builder = HaystackBuilder()
        injector = Injector()
        evaluator = Evaluator(
            judge_provider=config.scoring.judge_provider,
            judge_model=config.scoring.judge_model or "claude-3-5-haiku-20241022",
        )

        # Get task handler
        task = get_task(config.task_type, config)

        # Generate needles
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

        # Check cache
        cache_key = None
        if self._cache and config.cache_responses:
            cache_key = hashlib.sha256(
                f"{cell.model_config.provider}:{cell.model_config.model}:{prompt}".encode()
            ).hexdigest()
            cached = await self._cache.get(cache_key)  # type: ignore[attr-defined]
            if cached is not None:
                response = cached
                logger.debug("Cache hit for cell %s", cell.cell_id)
            else:
                response = None
        else:
            response = None

        # Call provider if not cached
        if response is None:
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

            if self._cache and config.cache_responses and cache_key:
                await self._cache.set(cache_key, response)  # type: ignore[attr-defined]
        else:
            latency_ms = 0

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

        # Capture needle details for result inspection
        needle_texts = [n.text for n in needles]
        expected_str = expected if isinstance(expected, str) else ", ".join(str(e) for e in expected)
        injection_depths = [f"{pt.actual_depth:.0%}" for pt in document.injection_points]

        return ResultRecord(
            experiment_id=exp_id,
            cell=cell,
            score=eval_result.score,
            is_correct=eval_result.is_correct,
            response_text=response.content,
            prompt_tokens=response.prompt_tokens,
            completion_tokens=response.completion_tokens,
            latency_ms=latency_ms if response is not None else 0,
            metadata={
                "evaluation_explanation": eval_result.explanation,
                "needle_texts": needle_texts,
                "expected_answer": expected_str,
                "actual_depths": injection_depths,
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
