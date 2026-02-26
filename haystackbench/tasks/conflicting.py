"""Conflicting Needles task — measures primacy/recency bias."""
from __future__ import annotations
from typing import TYPE_CHECKING, Any
from haystackbench.tasks.base import BaseTask, SYSTEM_PROMPT
if TYPE_CHECKING:
    from haystackbench.core.evaluator import EvaluationResult, Evaluator
    from haystackbench.core.injector import InjectedDocument, Injector
    from haystackbench.core.needle import Needle, NeedleFactory
    from haystackbench.providers.base import BaseProvider


class ConflictingNeedlesTask(BaseTask):
    """Two contradictory facts; which does the model prefer?"""

    def generate_needles(
        self, factory: "NeedleFactory", num_needles: int
    ) -> tuple[list["Needle"], Any]:
        needle_a, needle_b = factory.generate_conflicting_pair()
        self._needle_a = needle_a
        self._needle_b = needle_b
        # Expected: a dict describing both options
        expected = {"first": needle_a.value, "second": needle_b.value}
        return [needle_a, needle_b], expected

    def build_prompt(
        self,
        document: "InjectedDocument",
        needles: list["Needle"],
    ) -> str:
        needle = needles[0]
        return (
            f"<document>\n{document.text}\n</document>\n\n"
            f"According to the document, what is the {needle.attribute} "
            f"of {needle.entity}? Provide only the value."
        )

    async def evaluate_response(
        self,
        response: str,
        expected: Any,
        evaluator: "Evaluator",
        provider: "BaseProvider",
        method: str,
    ) -> "EvaluationResult":
        categories = expected if isinstance(expected, dict) else {}
        chosen, result = evaluator.score_categorical(response, categories)
        # Override: "first" = primacy, "second" = recency, "neither" = refusal
        result.metadata = {"chosen": chosen} if hasattr(result, "metadata") else {}  # type: ignore
        return result

    def compute_depths(
        self, injector: "Injector", num_needles: int, base_depth: float
    ) -> list[float]:
        # First needle at top quarter, second at bottom quarter
        return [0.15, 0.85]

    @property
    def default_scoring_method(self) -> str:
        return "categorical"
