"""Response evaluation and scoring for HaystackBench.

The Evaluator scores model responses against expected answers using
multiple configurable scoring methods.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from enum import Enum
from typing import Optional


class ScoringMethodEnum(str, Enum):
    """Internal scoring method identifiers."""
    EXACT = "exact"
    SUBSTRING = "substring"
    SEMANTIC = "semantic"
    LLM_JUDGE = "llm_judge"
    NUMERIC = "numeric"
    CATEGORICAL = "categorical"


@dataclass
class EvaluationResult:
    """Result of evaluating a single model response.

    Attributes:
        score: Float in [0.0, 1.0] indicating correctness.
        is_correct: Boolean threshold (score >= 0.5).
        method_used: Which scoring method produced this result.
        explanation: Human-readable explanation of the score.
        raw_response: The model's raw response text.
        expected: The expected answer.
    """

    score: float
    is_correct: bool
    method_used: str
    explanation: str = ""
    raw_response: str = ""
    expected: str = ""

    def __post_init__(self) -> None:
        self.score = max(0.0, min(1.0, self.score))
        if not hasattr(self, "is_correct") or self.is_correct is None:
            self.is_correct = self.score >= 0.5


@dataclass
class MultiNeedleEvaluationResult:
    """Evaluation result for M-RT tasks with per-needle scoring.

    Attributes:
        per_needle_scores: Score for each individual needle.
        aggregate_score: Mean of per-needle scores.
        all_correct: Whether all needles scored >= 0.5.
        num_needles: Total number of needles.
        num_correct: Number of needles scored correct.
    """

    per_needle_scores: list[float]
    aggregate_score: float
    all_correct: bool
    num_needles: int
    num_correct: int
    method_used: str = ""


def _normalize(text: str) -> str:
    """Normalize text for comparison: lowercase, strip, collapse whitespace."""
    text = unicodedata.normalize("NFKC", text)
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    # Remove common punctuation that varies between model outputs
    text = re.sub(r"[.,;:!?]$", "", text)
    return text


def _parse_numeric(text: str) -> Optional[float]:
    """Extract a numeric value from text.

    Tries to find the first number (integer or float) in the text.

    Args:
        text: Model response text.

    Returns:
        Parsed float value, or None if no number found.
    """
    # Try to find patterns like "42", "3.14", "1,234", "1,234.56", "10048"
    # Order matters: try thousands-separator format first (requires comma),
    # then plain numbers. Collect all matches and pick the longest.
    patterns = [
        r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?",  # with thousands separator (comma required)
        r"-?\d+(?:\.\d+)?",                   # simple integer or decimal
    ]
    all_matches: list[str] = []
    for pattern in patterns:
        all_matches.extend(re.findall(pattern, text))
    if not all_matches:
        return None
    # Take the longest match (most likely the full number), breaking ties
    # by preferring the last occurrence (models often state the answer last).
    best = max(all_matches, key=lambda m: (len(m.replace(",", "")), all_matches.index(m)))
    try:
        return float(best.replace(",", ""))
    except ValueError:
        return None


# ──────────────────────────────────────────────────────────────
# Evaluator
# ──────────────────────────────────────────────────────────────

class Evaluator:
    """Scores model responses against expected answers.

    Supports multiple scoring methods that can be selected automatically
    based on task type or specified explicitly.

    Args:
        semantic_threshold: Minimum cosine similarity to consider correct.
        numeric_tolerance: Relative tolerance for numeric comparison.
        judge_provider: Provider to use for LLM judge scoring.
        judge_model: Model to use for LLM judge scoring.
    """

    def __init__(
        self,
        semantic_threshold: float = 0.8,
        numeric_tolerance: float = 0.01,
        judge_provider: str = "anthropic",
        judge_model: str = "claude-haiku-4-5-20251001",
    ) -> None:
        self.semantic_threshold = semantic_threshold
        self.numeric_tolerance = numeric_tolerance
        self.judge_provider = judge_provider
        self.judge_model = judge_model
        self._sentence_model = None  # Lazy-loaded

    def score_response(
        self,
        response: str,
        expected: str | list[str],
        method: str = "substring",
    ) -> EvaluationResult:
        """Score a model response against expected answer(s).

        Args:
            response: The model's response text.
            expected: Expected answer string, or list of acceptable answers.
            method: Scoring method ('exact', 'substring', 'semantic', 'numeric').

        Returns:
            EvaluationResult with score, is_correct, and explanation.
        """
        if isinstance(expected, list):
            # Score against each and take the max
            best: Optional[EvaluationResult] = None
            for exp in expected:
                result = self._score_single(response, exp, method)
                if best is None or result.score > best.score:
                    best = result
            return best or EvaluationResult(
                score=0.0, is_correct=False, method_used=method,
                raw_response=response, expected=str(expected),
            )
        return self._score_single(response, expected, method)

    def score_multi_needle(
        self,
        response: str,
        expected_values: list[str],
        method: str = "substring",
    ) -> MultiNeedleEvaluationResult:
        """Score a response that should contain multiple needle values.

        Each expected value is scored independently and the aggregate
        is the mean of per-needle scores.

        Args:
            response: The model's response text.
            expected_values: List of values that should all appear in the response.
            method: Scoring method for each individual needle.

        Returns:
            MultiNeedleEvaluationResult with per-needle and aggregate scores.
        """
        per_scores: list[float] = []
        for expected in expected_values:
            result = self._score_single(response, expected, method)
            per_scores.append(result.score)

        agg = sum(per_scores) / len(per_scores) if per_scores else 0.0
        num_correct = sum(1 for s in per_scores if s >= 0.5)

        return MultiNeedleEvaluationResult(
            per_needle_scores=per_scores,
            aggregate_score=agg,
            all_correct=all(s >= 0.5 for s in per_scores),
            num_needles=len(expected_values),
            num_correct=num_correct,
            method_used=method,
        )

    def score_numeric(
        self,
        response: str,
        expected: float | str,
    ) -> EvaluationResult:
        """Score a response requiring a numeric answer.

        Args:
            response: Model response text.
            expected: Expected numeric value (float or string).

        Returns:
            EvaluationResult.
        """
        if isinstance(expected, str):
            try:
                expected_float = float(expected)
            except ValueError:
                return EvaluationResult(
                    score=0.0, is_correct=False, method_used="numeric",
                    explanation=f"Expected '{expected}' could not be parsed as number",
                    raw_response=response, expected=str(expected),
                )
        else:
            expected_float = expected

        parsed = _parse_numeric(response)
        if parsed is None:
            return EvaluationResult(
                score=0.0, is_correct=False, method_used="numeric",
                explanation="No numeric value found in response",
                raw_response=response, expected=str(expected),
            )

        denom = max(abs(expected_float), 1.0)
        rel_error = abs(parsed - expected_float) / denom

        if rel_error <= self.numeric_tolerance:
            return EvaluationResult(
                score=1.0, is_correct=True, method_used="numeric",
                explanation=f"Parsed {parsed} matches expected {expected_float} (error: {rel_error:.4f})",
                raw_response=response, expected=str(expected),
            )
        else:
            # Partial credit for close answers
            score = max(0.0, 1.0 - rel_error * 10)
            return EvaluationResult(
                score=score, is_correct=False, method_used="numeric",
                explanation=f"Parsed {parsed}, expected {expected_float} (error: {rel_error:.4f})",
                raw_response=response, expected=str(expected),
            )

    async def score_llm_judge(
        self,
        response: str,
        expected: str,
        provider_instance: object,
    ) -> EvaluationResult:
        """Score a response using an LLM as judge.

        Calls a judge model (typically the cheapest available) to assess
        whether the model response correctly contains the expected answer.

        Args:
            response: Model's response text.
            expected: Expected answer.
            provider_instance: A provider instance with an async complete() method.

        Returns:
            EvaluationResult based on judge's verdict.
        """
        judge_prompt = (
            f"You are a strict fact-checking judge evaluating whether a model response "
            f"correctly contains a specific expected answer.\n\n"
            f"Expected answer: {expected}\n\n"
            f"Model response: {response}\n\n"
            f"Does the model response correctly contain or express the expected answer? "
            f"Answer with only 'YES' or 'NO' on the first line, "
            f"followed by a one-sentence explanation."
        )

        try:
            judge_response = await provider_instance.complete(  # type: ignore[attr-defined]
                prompt=judge_prompt,
                model=self.judge_model,
                max_tokens=100,
                temperature=0.0,
            )
            verdict_text = judge_response.content.strip().upper()
            is_yes = verdict_text.startswith("YES")

            return EvaluationResult(
                score=1.0 if is_yes else 0.0,
                is_correct=is_yes,
                method_used="llm_judge",
                explanation=judge_response.content.strip(),
                raw_response=response,
                expected=expected,
            )
        except Exception as e:
            # If judge fails, fall back to substring match
            fallback = self._score_substring(response, expected)
            fallback.explanation = f"LLM judge failed ({e}), used substring fallback: {fallback.explanation}"
            fallback.method_used = "llm_judge_fallback"
            return fallback

    def score_categorical(
        self,
        response: str,
        categories: dict[str, str],
    ) -> tuple[str, EvaluationResult]:
        """Determine which category the response belongs to.

        Used for conflicting needle tasks to determine which fact the model chose.

        Args:
            response: Model's response text.
            categories: Mapping of category_name → expected_value.

        Returns:
            Tuple of (chosen_category, EvaluationResult).
        """
        normalized_response = _normalize(response)
        for category, value in categories.items():
            if _normalize(value) in normalized_response:
                return category, EvaluationResult(
                    score=1.0, is_correct=True, method_used="categorical",
                    explanation=f"Response matched category '{category}' with value '{value}'",
                    raw_response=response, expected=str(categories),
                )
        return "neither", EvaluationResult(
            score=0.0, is_correct=False, method_used="categorical",
            explanation="Response did not match any known category",
            raw_response=response, expected=str(categories),
        )

    def score_semantic(
        self,
        response: str,
        expected: str,
    ) -> EvaluationResult:
        """Score using semantic similarity via sentence-transformers.

        Falls back to substring match if sentence-transformers not installed.

        Args:
            response: Model's response text.
            expected: Expected answer.

        Returns:
            EvaluationResult.
        """
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore[import]
            import numpy as np

            if self._sentence_model is None:
                self._sentence_model = SentenceTransformer("all-MiniLM-L6-v2")

            embs = self._sentence_model.encode([response, expected])
            # Cosine similarity
            cos_sim = float(
                np.dot(embs[0], embs[1])
                / (np.linalg.norm(embs[0]) * np.linalg.norm(embs[1]) + 1e-8)
            )
            is_correct = cos_sim >= self.semantic_threshold
            return EvaluationResult(
                score=max(0.0, cos_sim),
                is_correct=is_correct,
                method_used="semantic",
                explanation=f"Cosine similarity: {cos_sim:.3f} (threshold: {self.semantic_threshold})",
                raw_response=response,
                expected=expected,
            )
        except ImportError:
            # Graceful degradation: fall back to substring
            result = self._score_substring(response, expected)
            result.method_used = "semantic_fallback_substring"
            result.explanation = "sentence-transformers not installed; using substring fallback. " + result.explanation
            return result

    # ──────────────────────────────────────────────────────────
    # Private helpers
    # ──────────────────────────────────────────────────────────

    def _score_single(
        self, response: str, expected: str, method: str
    ) -> EvaluationResult:
        """Route to the correct scoring function."""
        if method == "exact":
            return self._score_exact(response, expected)
        elif method == "substring":
            return self._score_substring(response, expected)
        elif method == "semantic":
            return self.score_semantic(response, expected)
        elif method == "numeric":
            return self.score_numeric(response, expected)
        else:
            # Default to substring
            return self._score_substring(response, expected)

    def _score_exact(self, response: str, expected: str) -> EvaluationResult:
        """Exact match after normalization."""
        norm_r = _normalize(response)
        norm_e = _normalize(expected)
        is_correct = norm_r == norm_e
        return EvaluationResult(
            score=1.0 if is_correct else 0.0,
            is_correct=is_correct,
            method_used="exact",
            explanation=f"Normalized response: '{norm_r}' | Expected: '{norm_e}'",
            raw_response=response,
            expected=expected,
        )

    def _score_substring(self, response: str, expected: str) -> EvaluationResult:
        """Check if expected value is a substring of the response."""
        norm_r = _normalize(response)
        norm_e = _normalize(expected)
        is_correct = norm_e in norm_r
        return EvaluationResult(
            score=1.0 if is_correct else 0.0,
            is_correct=is_correct,
            method_used="substring",
            explanation=(
                f"'{norm_e}' {'found' if is_correct else 'NOT found'} in response"
            ),
            raw_response=response,
            expected=expected,
        )
