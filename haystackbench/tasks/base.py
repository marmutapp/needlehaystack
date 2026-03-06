"""Abstract base class for NIAH task implementations."""
from __future__ import annotations
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Optional
if TYPE_CHECKING:
    from haystackbench.config.schema import ExperimentConfig
    from haystackbench.core.evaluator import EvaluationResult, Evaluator
    from haystackbench.core.injector import InjectedDocument, Injector
    from haystackbench.core.needle import Needle, NeedleFactory
    from haystackbench.providers.base import BaseProvider

SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer questions using ONLY information "
    "explicitly stated in the provided text. Do not use prior knowledge."
)


class BaseTask(ABC):
    """Abstract base for all NIAH task implementations.

    Each task controls: needle generation, prompt construction, depth computation,
    and response evaluation.
    """

    def __init__(self, config: "ExperimentConfig") -> None:
        self.config = config

    @abstractmethod
    def generate_needles(
        self,
        factory: "NeedleFactory",
        num_needles: int,
    ) -> tuple[list["Needle"], Any]:
        """Generate needles and return (needles, expected_answer).

        Args:
            factory: NeedleFactory for generating synthetic needles.
            num_needles: Number of needles to generate.

        Returns:
            Tuple of (list_of_needles, expected_answer).
            expected_answer format varies by task type.
        """

    @abstractmethod
    def build_prompt(
        self,
        document: "InjectedDocument",
        needles: list["Needle"],
    ) -> str:
        """Build the full prompt string from an injected document."""

    def build_system_prompt(self) -> str:
        """Return the system prompt for this task."""
        return SYSTEM_PROMPT

    @abstractmethod
    async def evaluate_response(
        self,
        response: str,
        expected: Any,
        evaluator: "Evaluator",
        provider: "BaseProvider",
        method: str,
    ) -> "EvaluationResult":
        """Evaluate the model's response."""

    def compute_depths(
        self,
        injector: "Injector",
        num_needles: int,
        base_depth: float,
    ) -> list[float]:
        """Compute depth positions for injecting needles.

        For a single needle, always uses base_depth directly.
        For multiple needles, dispatches based on config.depth_distribution.
        """
        if num_needles == 1:
            return [base_depth]
        dist = getattr(self.config, "depth_distribution", "uniform")
        if dist == "centered":
            return injector.compute_depths_centered(num_needles, base_depth)
        if dist == "random":
            return injector.compute_depths_random(num_needles)
        if dist == "bookends":
            return injector.compute_depths_bookends(num_needles)
        return injector.compute_depths_uniform(num_needles)

    @property
    def default_scoring_method(self) -> str:
        return "substring"
