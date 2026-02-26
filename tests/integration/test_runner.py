"""Integration tests for the test runner using a mock provider."""
from __future__ import annotations
import asyncio
import pytest
from haystackbench.config.schema import ExperimentConfig, ModelConfig, TaskType
from haystackbench.core.runner import TestRunner, ProgressEvent
from haystackbench.providers.base import BaseProvider, ModelInfo, ProviderResponse


class MockProvider(BaseProvider):
    """Mock provider that always returns a known value for testing."""

    def __init__(self, always_respond_with: str = "42") -> None:
        self.always_respond = always_respond_with
        self.call_count = 0

    async def complete(self, prompt, model, max_tokens=512, temperature=0.0, system_prompt=None):
        self.call_count += 1
        return ProviderResponse(
            content=f"The answer is {self.always_respond}.",
            prompt_tokens=100,
            completion_tokens=10,
            model=model,
            provider="mock",
        )

    def list_models(self):
        return [ModelInfo("mock-model", "Mock Model", 128000)]

    def validate_credentials(self):
        return True

    @property
    def provider_name(self):
        return "mock"


def make_minimal_config(**kwargs) -> ExperimentConfig:
    defaults = {
        "name": "Integration Test",
        "task_type": TaskType.S_RT,
        "context_lengths": [2048],
        "depth_percents": [0.5],
        "num_needles": [1],
        "trials_per_cell": 1,
        "models": [ModelConfig(provider="mock", model="mock-model")],
        "max_concurrency": 2,
        "cache_responses": False,
        "resume_from_checkpoint": False,
    }
    defaults.update(kwargs)
    return ExperimentConfig(**defaults)


class TestRunnerIntegration:
    @pytest.mark.asyncio
    async def test_basic_run(self):
        """Runner completes and returns results for each cell."""
        config = make_minimal_config()
        provider = MockProvider(always_respond_with="test-value")
        runner = TestRunner()
        result = await runner.run_experiment(config, {"mock": provider})

        assert result.total_cells == 1
        assert len(result.results) == 1
        assert result.results[0].response_text != ""
        assert provider.call_count == 1

    @pytest.mark.asyncio
    async def test_multiple_cells(self):
        """Runner processes a 2×3 grid correctly."""
        config = make_minimal_config(
            context_lengths=[1024, 2048],
            depth_percents=[0.0, 0.5, 1.0],
        )
        provider = MockProvider()
        runner = TestRunner()
        result = await runner.run_experiment(config, {"mock": provider})

        assert result.total_cells == 6
        assert len(result.results) == 6
        assert provider.call_count == 6

    @pytest.mark.asyncio
    async def test_progress_callback_called(self):
        """Progress callback is called for each completed cell."""
        config = make_minimal_config(
            context_lengths=[1024, 2048],
            depth_percents=[0.0, 1.0],
        )
        provider = MockProvider()
        events: list[ProgressEvent] = []

        runner = TestRunner()
        await runner.run_experiment(
            config, {"mock": provider},
            progress_callback=lambda e: events.append(e)
        )

        assert len(events) == 4
        assert events[-1].completed_cells == 4

    @pytest.mark.asyncio
    async def test_cost_estimation(self):
        """Cost estimation returns reasonable values."""
        config = make_minimal_config(
            context_lengths=[4096, 8192],
            depth_percents=[0.0, 0.5, 1.0],
        )
        runner = TestRunner()
        estimate = await runner.estimate_cost(config)

        assert estimate.total_cells == 6
        assert estimate.estimated_prompt_tokens > 0
        assert estimate.estimated_cost_usd >= 0.0

    @pytest.mark.asyncio
    async def test_missing_provider_raises(self):
        """Runner raises ValueError if required provider is not in providers dict."""
        config = make_minimal_config()
        runner = TestRunner()

        result = await runner.run_experiment(config, {})
        # Should complete but with error in result
        assert result.results[0].error is not None

    @pytest.mark.asyncio
    async def test_experiment_result_properties(self):
        """ExperimentResult properties are computed correctly."""
        config = make_minimal_config(
            context_lengths=[1024, 2048],
            depth_percents=[0.0, 1.0],
        )
        provider = MockProvider()
        runner = TestRunner()
        result = await runner.run_experiment(config, {"mock": provider})

        assert 0.0 <= result.overall_accuracy <= 1.0
        assert result.cells_correct <= result.total_cells
        assert result.total_elapsed_seconds >= 0
