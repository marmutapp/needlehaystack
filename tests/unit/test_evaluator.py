"""Unit tests for response evaluation and scoring."""
from __future__ import annotations
import pytest
from haystackbench.core.evaluator import Evaluator, EvaluationResult, MultiNeedleEvaluationResult


class TestEvaluator:
    def setup_method(self):
        self.evaluator = Evaluator()

    def test_exact_match_correct(self):
        result = self.evaluator.score_response("42", "42", method="exact")
        assert result.is_correct
        assert result.score == 1.0

    def test_exact_match_incorrect(self):
        result = self.evaluator.score_response("41", "42", method="exact")
        assert not result.is_correct
        assert result.score == 0.0

    def test_exact_match_case_insensitive(self):
        result = self.evaluator.score_response("HELLO", "hello", method="exact")
        assert result.is_correct

    def test_exact_match_whitespace_normalized(self):
        result = self.evaluator.score_response("  42  ", "42", method="exact")
        assert result.is_correct

    def test_substring_match_correct(self):
        result = self.evaluator.score_response(
            "The value is 42 standard cycles.", "42", method="substring"
        )
        assert result.is_correct
        assert result.score == 1.0

    def test_substring_match_incorrect(self):
        result = self.evaluator.score_response(
            "The value is 41 standard cycles.", "42", method="substring"
        )
        assert not result.is_correct
        assert result.score == 0.0

    def test_substring_case_insensitive(self):
        result = self.evaluator.score_response(
            "The answer is ZYRANTHEX-7.", "Zyranthex-7", method="substring"
        )
        assert result.is_correct

    def test_score_numeric_exact(self):
        result = self.evaluator.score_numeric("The answer is 42.", 42)
        assert result.is_correct
        assert result.score == 1.0

    def test_score_numeric_with_tolerance(self):
        result = self.evaluator.score_numeric("The answer is 42.01", 42.0)
        assert result.is_correct  # Within 1% tolerance

    def test_score_numeric_outside_tolerance(self):
        result = self.evaluator.score_numeric("The answer is 100", 42.0)
        assert not result.is_correct

    def test_score_numeric_no_number_in_response(self):
        result = self.evaluator.score_numeric("I don't know the answer.", 42)
        assert not result.is_correct
        assert result.score == 0.0

    def test_score_numeric_with_commas(self):
        result = self.evaluator.score_numeric("The total is 1,234", 1234)
        assert result.is_correct

    def test_score_multi_needle_all_correct(self):
        result = self.evaluator.score_multi_needle(
            "Values: 42, 100, 7",
            ["42", "100", "7"],
            method="substring",
        )
        assert isinstance(result, MultiNeedleEvaluationResult)
        assert result.all_correct
        assert result.aggregate_score == 1.0
        assert result.num_correct == 3

    def test_score_multi_needle_partial(self):
        result = self.evaluator.score_multi_needle(
            "Values: 42, 100",
            ["42", "100", "999"],
            method="substring",
        )
        assert not result.all_correct
        assert result.num_correct == 2
        assert result.aggregate_score == pytest.approx(2/3, abs=0.01)

    def test_score_multi_needle_none_correct(self):
        result = self.evaluator.score_multi_needle(
            "I don't know",
            ["42", "100", "7"],
            method="substring",
        )
        assert not result.all_correct
        assert result.num_correct == 0
        assert result.aggregate_score == 0.0

    def test_score_categorical_first(self):
        categories = {"first": "412", "second": "891"}
        chosen, result = self.evaluator.score_categorical("The value is 412 degrees.", categories)
        assert chosen == "first"

    def test_score_categorical_second(self):
        categories = {"first": "412", "second": "891"}
        chosen, result = self.evaluator.score_categorical("The value is 891 degrees.", categories)
        assert chosen == "second"

    def test_score_categorical_neither(self):
        categories = {"first": "412", "second": "891"}
        chosen, result = self.evaluator.score_categorical("I cannot determine the answer.", categories)
        assert chosen == "neither"

    def test_score_response_list_expected(self):
        result = self.evaluator.score_response("The answer is 42", ["41", "42", "43"], method="substring")
        assert result.is_correct

    def test_evaluation_result_fields(self):
        result = EvaluationResult(score=0.8, is_correct=True, method_used="test")
        assert result.score == 0.8
        assert result.is_correct
        assert result.method_used == "test"

    def test_score_clamped_between_0_and_1(self):
        result = EvaluationResult(score=1.5, is_correct=True, method_used="test")
        assert result.score <= 1.0

    def test_score_negative_clamped(self):
        result = EvaluationResult(score=-0.5, is_correct=False, method_used="test")
        assert result.score >= 0.0
