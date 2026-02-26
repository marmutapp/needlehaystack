"""M-RS: Multi-Needle Reasoning task."""
from __future__ import annotations
from typing import TYPE_CHECKING, Any
from haystackbench.tasks.base import BaseTask, SYSTEM_PROMPT
if TYPE_CHECKING:
    from haystackbench.core.evaluator import EvaluationResult, Evaluator
    from haystackbench.core.injector import InjectedDocument
    from haystackbench.core.needle import Needle, NeedleFactory
    from haystackbench.providers.base import BaseProvider


class MultiReasoningTask(BaseTask):
    """M-RS: Multiple needles contain numeric facts; model must synthesize them."""

    def generate_needles(
        self, factory: "NeedleFactory", num_needles: int
    ) -> tuple[list["Needle"], Any]:
        needles = factory.generate_numeric_batch(max(num_needles, 2))
        values = [int(n.value) for n in needles]
        reasoning = getattr(self.config.needle_config, "reasoning_type", "sum")
        if reasoning == "sum":
            answer = str(sum(values))
        elif reasoning == "max":
            best = max(needles, key=lambda n: int(n.value))
            answer = best.entity
        elif reasoning == "min":
            least = min(needles, key=lambda n: int(n.value))
            answer = least.entity
        elif reasoning == "mean":
            answer = f"{sum(values) / len(values):.2f}"
        else:
            answer = str(sum(values))
        return needles, answer

    def build_prompt(
        self,
        document: "InjectedDocument",
        needles: list["Needle"],
    ) -> str:
        reasoning = getattr(self.config.needle_config, "reasoning_type", "sum")
        attr = needles[0].attribute if needles else "value"
        if reasoning == "sum":
            question = f"What is the total (sum) of all {attr} values mentioned in the document?"
        elif reasoning == "max":
            question = f"Which entity has the highest {attr}?"
        elif reasoning == "min":
            question = f"Which entity has the lowest {attr}?"
        elif reasoning == "mean":
            question = f"What is the average {attr} across all entities mentioned?"
        else:
            question = f"What is the total (sum) of all {attr} values?"
        return (
            f"<document>\n{document.text}\n</document>\n\n"
            f"{question}\n"
            f"Use only the information in the document. Provide only the answer value."
        )

    async def evaluate_response(
        self,
        response: str,
        expected: Any,
        evaluator: "Evaluator",
        provider: "BaseProvider",
        method: str,
    ) -> "EvaluationResult":
        reasoning = getattr(self.config.needle_config, "reasoning_type", "sum")
        if reasoning in ("sum", "mean"):
            result = evaluator.score_numeric(response, str(expected))
            if not result.is_correct and method == "llm_judge":
                return await evaluator.score_llm_judge(response, str(expected), provider)
            return result
        # max/min: entity name match
        return evaluator.score_response(response, str(expected), "substring")

    @property
    def default_scoring_method(self) -> str:
        return "numeric"
