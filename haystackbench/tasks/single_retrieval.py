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
        if needle.question:
            # User supplied a fully custom question
            question_line = needle.question
        elif not needle.entity:
            # Custom needle without an explicit question — ask for the value
            # mentioned in the needle text (truncated for readability)
            snippet = needle.text[:100].rstrip()
            ellipsis = "…" if len(needle.text) > 100 else ""
            question_line = (
                f'what value is stated in the following: "{snippet}{ellipsis}"? '
                f"Provide only the value, nothing else."
            )
        else:
            question_line = (
                f"what is the {needle.attribute} of {needle.entity}? "
                f"Provide only the value, nothing else."
            )
        return (
            f"<document>\n{document.text}\n</document>\n\n"
            f"Based solely on the document above, {question_line}"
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
        scoring = method
        if method == "auto":
            try:
                float(str(expected))
                scoring = "numeric"
            except ValueError:
                scoring = "substring"
        return evaluator.score_response(response, str(expected), scoring)

    @property
    def default_scoring_method(self) -> str:
        return "auto"
