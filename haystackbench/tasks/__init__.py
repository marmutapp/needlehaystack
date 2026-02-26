"""Task registry for HaystackBench."""
from __future__ import annotations
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from haystackbench.config.schema import ExperimentConfig

from haystackbench.tasks.base import BaseTask
from haystackbench.tasks.single_retrieval import SingleRetrievalTask
from haystackbench.tasks.multi_retrieval import MultiRetrievalTask
from haystackbench.tasks.multi_reasoning import MultiReasoningTask
from haystackbench.tasks.ancestral_trace import AncestralTraceTask
from haystackbench.tasks.counting import CountingTask
from haystackbench.tasks.key_value import KeyValueTask
from haystackbench.tasks.conflicting import ConflictingNeedlesTask

TASK_REGISTRY: dict[str, type[BaseTask]] = {
    "s_rt": SingleRetrievalTask,
    "m_rt": MultiRetrievalTask,
    "m_rs": MultiReasoningTask,
    "atc": AncestralTraceTask,
    "counting": CountingTask,
    "key_value": KeyValueTask,
    "conflicting": ConflictingNeedlesTask,
}


def get_task(task_type: str, config: "ExperimentConfig") -> BaseTask:
    """Instantiate the correct task class for a given task type.

    Args:
        task_type: Task type string (e.g. 's_rt', 'm_rt', 'atc').
        config: The experiment configuration.

    Returns:
        BaseTask instance for the specified task type.

    Raises:
        ValueError: If task_type is not recognized.
    """
    key = task_type.lower().replace("-", "_")
    if key not in TASK_REGISTRY:
        available = ", ".join(sorted(TASK_REGISTRY.keys()))
        raise ValueError(f"Unknown task type '{task_type}'. Available: {available}")
    return TASK_REGISTRY[key](config)


__all__ = [
    "BaseTask", "SingleRetrievalTask", "MultiRetrievalTask", "MultiReasoningTask",
    "AncestralTraceTask", "CountingTask", "KeyValueTask", "ConflictingNeedlesTask",
    "TASK_REGISTRY", "get_task",
]
