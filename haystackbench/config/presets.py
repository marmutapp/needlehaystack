"""Named preset configurations for common experiment setups."""

from __future__ import annotations

from haystackbench.config.defaults import (
    DEFAULT_CONTEXT_LENGTHS_FULL,
    DEFAULT_CONTEXT_LENGTHS_LARGE,
    DEFAULT_CONTEXT_LENGTHS_QUICK,
    DEFAULT_CONTEXT_LENGTHS_STANDARD,
    DEFAULT_DEPTH_PERCENTS_FULL,
    DEFAULT_DEPTH_PERCENTS_QUICK,
    DEFAULT_DEPTH_PERCENTS_STANDARD,
)
from haystackbench.config.schema import (
    ExperimentConfig,
    HaystackConfig,
    HaystackSource,
    NeedleConfig,
    ScoringConfig,
    ScoringMethod,
    TaskType,
)


def _base_s_rt_config(**overrides: object) -> ExperimentConfig:
    """Create a base S-RT config."""
    defaults: dict[str, object] = {
        "name": "S-RT Benchmark",
        "task_type": TaskType.S_RT,
        "needle_config": NeedleConfig(),
        "haystack_config": HaystackConfig(source=HaystackSource.PAUL_GRAHAM),
        "scoring": ScoringConfig(method=ScoringMethod.SUBSTRING),
    }
    defaults.update(overrides)
    return ExperimentConfig(**defaults)


PRESET_REGISTRY: dict[str, ExperimentConfig] = {
    "quick": _base_s_rt_config(
        name="Quick S-RT (3 lengths × 5 depths × 1 trial)",
        description="Fast overview — 4K, 16K, 65K tokens × 5 depths. ~15 cells per model.",
        context_lengths=DEFAULT_CONTEXT_LENGTHS_QUICK,
        depth_percents=DEFAULT_DEPTH_PERCENTS_QUICK,
        trials_per_cell=1,
    ),
    "standard": _base_s_rt_config(
        name="Standard S-RT (6 lengths × 11 depths × 1 trial)",
        description="Typical benchmark — 4K–131K tokens × 11 depths. ~66 cells per model.",
        context_lengths=DEFAULT_CONTEXT_LENGTHS_STANDARD,
        depth_percents=DEFAULT_DEPTH_PERCENTS_STANDARD,
        trials_per_cell=1,
    ),
    "full": _base_s_rt_config(
        name="Full S-RT (9 lengths × 21 depths × 3 trials)",
        description="Publication-quality — 4K–1M tokens × 21 depths × 3 trials. ~567 cells per model.",
        context_lengths=DEFAULT_CONTEXT_LENGTHS_FULL,
        depth_percents=DEFAULT_DEPTH_PERCENTS_FULL,
        trials_per_cell=3,
        timeout_seconds=300,
    ),
    "large_context": _base_s_rt_config(
        name="Large Context (4 lengths × 11 depths × 1 trial)",
        description="Long-context sweep — 128K, 256K, 512K, 1M tokens × 11 depths. ~44 cells per model.",
        context_lengths=DEFAULT_CONTEXT_LENGTHS_LARGE,
        depth_percents=DEFAULT_DEPTH_PERCENTS_STANDARD,
        trials_per_cell=1,
        timeout_seconds=300,
    ),
    "needlebench_32k": ExperimentConfig(
        name="NeedleBench 32K Replication",
        description="Replicates NeedleBench's 32K evaluation setup.",
        task_type=TaskType.S_RT,
        context_lengths=[1000, 2000, 4000, 8000, 16000, 32000],
        depth_percents=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        trials_per_cell=1,
        needle_config=NeedleConfig(),
        haystack_config=HaystackConfig(source=HaystackSource.PAUL_GRAHAM),
        scoring=ScoringConfig(method=ScoringMethod.SUBSTRING),
    ),
    "needlebench_128k": ExperimentConfig(
        name="NeedleBench 128K Replication",
        description="Replicates NeedleBench's 128K evaluation setup.",
        task_type=TaskType.S_RT,
        context_lengths=[1000, 2000, 4000, 8000, 16000, 32000, 64000, 128000],
        depth_percents=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        trials_per_cell=1,
        needle_config=NeedleConfig(),
        haystack_config=HaystackConfig(source=HaystackSource.PAUL_GRAHAM),
        scoring=ScoringConfig(method=ScoringMethod.SUBSTRING),
    ),
    "needlebench_1m": ExperimentConfig(
        name="NeedleBench 1M Replication",
        description="Extended NeedleBench evaluation up to 1M-token context windows.",
        task_type=TaskType.S_RT,
        context_lengths=[4000, 16000, 64000, 128000, 262144, 524288, 950000],
        depth_percents=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        trials_per_cell=1,
        timeout_seconds=300,
        needle_config=NeedleConfig(),
        haystack_config=HaystackConfig(source=HaystackSource.PAUL_GRAHAM),
        scoring=ScoringConfig(method=ScoringMethod.SUBSTRING),
    ),
}


def get_preset(name: str) -> ExperimentConfig:
    """Get a named preset configuration.

    Args:
        name: Preset name. One of: quick, standard, full, large_context, needlebench_32k, needlebench_128k, needlebench_1m.

    Returns:
        A copy of the preset ExperimentConfig (safe to modify).

    Raises:
        ValueError: If the preset name is not recognized.
    """
    if name not in PRESET_REGISTRY:
        available = ", ".join(sorted(PRESET_REGISTRY.keys()))
        raise ValueError(f"Unknown preset '{name}'. Available presets: {available}")
    # Return a deep copy so callers can modify without affecting the registry
    return PRESET_REGISTRY[name].model_copy(deep=True)


def list_presets() -> list[dict[str, str]]:
    """List all available presets with their names and descriptions."""
    return [
        {
            "name": name,
            "description": config.description or "",
            "task_type": config.task_type,
            "total_cells_per_model": str(
                len(config.context_lengths) * len(config.depth_percents) * config.trials_per_cell
            ),
        }
        for name, config in PRESET_REGISTRY.items()
    ]
