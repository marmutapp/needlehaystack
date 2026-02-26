"""Counting Task: count occurrences of a specific needle pattern."""
from __future__ import annotations
from typing import TYPE_CHECKING, Any
from haystackbench.tasks.base import BaseTask, SYSTEM_PROMPT
if TYPE_CHECKING:
    from haystackbench.core.evaluator import EvaluationResult, Evaluator
    from haystackbench.core.injector import InjectedDocument, Injector
    from haystackbench.core.needle import Needle, NeedleFactory
    from haystackbench.providers.base import BaseProvider


class CountingTask(BaseTask):
    """Count the exact number of times a needle appears in the document."""

    def generate_needles(
        self, factory: "NeedleFactory", num_needles: int
    ) -> tuple[list["Needle"], Any]:
        # Use num_needles as the count; generate one distinct needle
        needle = factory.generate_single()
        self._count = max(num_needles, 1)
        # Return the same needle repeated — runner will inject at multiple depths
        return [needle] * self._count, str(self._count)

    def build_prompt(
        self,
        document: "InjectedDocument",
        needles: list["Needle"],
    ) -> str:
        needle = needles[0]
        return (
            f"<document>\n{document.text}\n</document>\n\n"
            f"How many times does the following text appear in the document above?\n"
            f'"{needle.text}"\n\n'
            f"Answer with only a single integer."
        )

    async def evaluate_response(
        self,
        response: str,
        expected: Any,
        evaluator: "Evaluator",
        provider: "BaseProvider",
        method: str,
    ) -> "EvaluationResult":
        return evaluator.score_numeric(response, str(expected))

    def compute_depths(
        self, injector: "Injector", num_needles: int, base_depth: float
    ) -> list[float]:
        return injector.compute_depths_uniform(num_needles)

    @property
    def default_scoring_method(self) -> str:
        return "numeric"
