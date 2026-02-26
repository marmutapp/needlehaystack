"""Key-Value Retrieval task."""
from __future__ import annotations
from typing import TYPE_CHECKING, Any
from haystackbench.tasks.base import BaseTask, SYSTEM_PROMPT
if TYPE_CHECKING:
    from haystackbench.core.evaluator import EvaluationResult, Evaluator
    from haystackbench.core.injector import InjectedDocument, Injector
    from haystackbench.core.needle import Needle, NeedleFactory
    from haystackbench.providers.base import BaseProvider


class KeyValueTask(BaseTask):
    """Scatter N key-value pairs; query for one specific key's value."""

    def generate_needles(
        self, factory: "NeedleFactory", num_needles: int
    ) -> tuple[list["Needle"], Any]:
        kv_pairs = factory.generate_kv_pairs(max(num_needles, 2))
        # Query for the middle key
        target_idx = len(kv_pairs) // 2
        target = kv_pairs[target_idx]
        self._target_key = target.key
        self._target_value = target.value
        # Wrap KVNeedle → Needle-like for runner compatibility
        from haystackbench.core.needle import Needle
        needles = [
            Needle(text=kv.text, entity=kv.key, attribute="value", value=kv.value)
            for kv in kv_pairs
        ]
        return needles, target.value

    def build_prompt(
        self,
        document: "InjectedDocument",
        needles: list["Needle"],
    ) -> str:
        target_key = getattr(self, "_target_key", needles[len(needles)//2].entity)
        return (
            f"<document>\n{document.text}\n</document>\n\n"
            f"What is the value for the key '{target_key}'? "
            f"Provide only the value, nothing else."
        )

    async def evaluate_response(
        self,
        response: str,
        expected: Any,
        evaluator: "Evaluator",
        provider: "BaseProvider",
        method: str,
    ) -> "EvaluationResult":
        return evaluator.score_response(response, str(expected), "exact")

    def compute_depths(
        self, injector: "Injector", num_needles: int, base_depth: float
    ) -> list[float]:
        return injector.compute_depths_uniform(num_needles)

    @property
    def default_scoring_method(self) -> str:
        return "exact"
