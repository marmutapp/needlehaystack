"""Core engine for HaystackBench — needle generation, haystack building, evaluation, and running."""

from haystackbench.core.needle import Needle, NeedleFactory, RelationalNeedleSet
from haystackbench.core.haystack import Haystack, HaystackBuilder, count_tokens
from haystackbench.core.injector import Injector, InjectedDocument
from haystackbench.core.evaluator import Evaluator, EvaluationResult
from haystackbench.core.runner import TestRunner, ExperimentResult, ResultRecord

__all__ = [
    "Needle",
    "NeedleFactory",
    "RelationalNeedleSet",
    "Haystack",
    "HaystackBuilder",
    "count_tokens",
    "Injector",
    "InjectedDocument",
    "Evaluator",
    "EvaluationResult",
    "TestRunner",
    "ExperimentResult",
    "ResultRecord",
]
