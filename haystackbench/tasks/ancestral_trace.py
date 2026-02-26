"""ATC: Ancestral Trace Challenge task."""
from __future__ import annotations
from typing import TYPE_CHECKING, Any
from haystackbench.tasks.base import BaseTask
if TYPE_CHECKING:
    from haystackbench.core.evaluator import EvaluationResult, Evaluator
    from haystackbench.core.injector import InjectedDocument, Injector
    from haystackbench.core.needle import Needle, NeedleFactory, RelationalNeedleSet
    from haystackbench.providers.base import BaseProvider


class AncestralTraceTask(BaseTask):
    """ATC: All text is relational facts; model must trace multi-hop reasoning."""

    def generate_needles(
        self, factory: "NeedleFactory", num_needles: int
    ) -> tuple[list["Needle"], Any]:
        hop_depth = getattr(self.config.needle_config, "atc_hop_depth", 3)
        structure = getattr(self.config.needle_config, "atc_structure", "chain")
        relationship = getattr(self.config.needle_config, "atc_relationship_type", "parent")
        needle_set = factory.generate_relational_chain(
            hop_depth=hop_depth,
            structure=structure,
            relationship_type=relationship,
        )
        # Store the needle_set for prompt building
        self._current_needle_set = needle_set
        # Wrap as Needle-like objects for compatibility with the runner
        from haystackbench.core.needle import Needle
        wrapped = [
            Needle(text=n.text, entity=n.subject, attribute="relationship", value=n.obj)
            for n in needle_set.needles
        ]
        return wrapped, needle_set.answer_entity

    def build_prompt(
        self,
        document: "InjectedDocument",
        needles: list["Needle"],
    ) -> str:
        needle_set = getattr(self, "_current_needle_set", None)
        if needle_set is None:
            query_entity = needles[-1].entity if needles else "Unknown"
            relationship = "ancestor"
            return (
                f"<document>\n{document.text}\n</document>\n\n"
                f"Based only on the relationships described, who is the {relationship} "
                f"of {query_entity}? Answer with only the person's full name."
            )
        return (
            f"<document>\n{document.text}\n</document>\n\n"
            f"Based only on the relationships described in the document, "
            f"who is the {needle_set.query_relationship} of {needle_set.query_entity}? "
            f"Answer with only the person's full name."
        )

    def build_system_prompt(self) -> str:
        return (
            "You are a logical reasoning assistant. Use ONLY the relationships "
            "explicitly stated in the provided text. Do not use prior knowledge."
        )

    async def evaluate_response(
        self,
        response: str,
        expected: Any,
        evaluator: "Evaluator",
        provider: "BaseProvider",
        method: str,
    ) -> "EvaluationResult":
        return evaluator.score_response(response, str(expected), "substring")

    def compute_depths(
        self, injector: "Injector", num_needles: int, base_depth: float
    ) -> list[float]:
        # ATC uses the injector's relational injection (full doc = needles)
        return injector.compute_depths_uniform(num_needles)

    @property
    def default_scoring_method(self) -> str:
        return "exact"
