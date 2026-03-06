"""M-RT: Multi-Needle Retrieval task."""
from __future__ import annotations
from typing import TYPE_CHECKING, Any
from haystackbench.tasks.base import BaseTask, SYSTEM_PROMPT
if TYPE_CHECKING:
    from haystackbench.core.evaluator import EvaluationResult, Evaluator
    from haystackbench.core.injector import InjectedDocument, Injector
    from haystackbench.core.needle import Needle, NeedleFactory
    from haystackbench.providers.base import BaseProvider


class MultiRetrievalTask(BaseTask):
    """M-RT: Insert N needles and require the model to retrieve ALL values."""

    def generate_needles(
        self, factory: "NeedleFactory", num_needles: int
    ) -> tuple[list["Needle"], Any]:
        needles = factory.generate_batch(max(num_needles, 1), ensure_unique=True)
        expected_values = [n.value for n in needles]
        return needles, expected_values

    def build_prompt(
        self,
        document: "InjectedDocument",
        needles: list["Needle"],
    ) -> str:
        # Custom needles have no entity — build a numbered-list style prompt
        if not needles[0].entity:
            items = "\n".join(
                f"{i + 1}. {n.question or n.text[:100]}"
                for i, n in enumerate(needles)
            )
            return (
                f"<document>\n{document.text}\n</document>\n\n"
                f"Based solely on the document above, find the value stated for "
                f"each of the following:\n{items}\n"
                f"Format: one value per line, in the same order as listed above."
            )
        attrs = list({n.attribute for n in needles})
        attr_str = attrs[0] if len(attrs) == 1 else "attribute"
        entities_str = ", ".join(n.entity for n in needles)
        return (
            f"<document>\n{document.text}\n</document>\n\n"
            f"Based solely on the document above, list the {attr_str} values for "
            f"these entities: {entities_str}.\n"
            f"Format: one value per line, in the same order as the entities listed."
        )

    def build_system_prompt(self) -> str:
        return SYSTEM_PROMPT

    async def evaluate_response(
        self,
        response: str,
        expected: Any,
        evaluator: "Evaluator",
        provider: "BaseProvider",
        method: str,
    ) -> "EvaluationResult":
        expected_list = expected if isinstance(expected, list) else [expected]
        multi_result = evaluator.score_multi_needle(response, expected_list, method)
        # Return as a standard EvaluationResult
        from haystackbench.core.evaluator import EvaluationResult
        return EvaluationResult(
            score=multi_result.aggregate_score,
            is_correct=multi_result.all_correct,
            method_used=multi_result.method_used,
            explanation=f"{multi_result.num_correct}/{multi_result.num_needles} needles found",
            raw_response=response,
            expected=str(expected),
        )

    def compute_depths(self, injector: "Injector", num_needles: int, base_depth: float) -> list[float]:
        return super().compute_depths(injector, num_needles, base_depth)

    @property
    def default_scoring_method(self) -> str:
        return "substring"
