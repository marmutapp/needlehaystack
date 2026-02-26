"""S-RT: Single-Needle Retrieval task."""
from __future__ import annotations
from typing import TYPE_CHECKING, Any
from haystackbench.tasks.base import BaseTask, SYSTEM_PROMPT
if TYPE_CHECKING:
    from haystackbench.core.evaluator import EvaluationResult, Evaluator
    from haystackbench.core.injector import InjectedDocument
    from haystackbench.core.needle import Needle, NeedleFactory
    from haystackbench.providers.base import BaseProvider


class SingleRetrievalTask(BaseTask):
    """S-RT: Insert one needle at a specific depth and query for its value.

    This is the classic Kamradt NIAH task — the foundation of long-context evaluation.
    """

    def generate_needles(
        self, factory: "NeedleFactory", num_needles: int
    ) -> tuple[list["Needle"], Any]:
        needle = factory.generate_single()
        return [needle], needle.value

    def build_prompt(
        self,
        document: "InjectedDocument",
        needles: list["Needle"],
    ) -> str:
        needle = needles[0]
        return (
            f"<document>\n{document.text}\n</document>\n\n"
            f"Based solely on the document above, what is the {needle.attribute} "
            f"of {needle.entity}? Provide only the value, nothing else."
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
        if method == "llm_judge":
            return await evaluator.score_llm_judge(response, str(expected), provider)
        return evaluator.score_response(response, str(expected), method)

    @property
    def default_scoring_method(self) -> str:
        return "substring"
