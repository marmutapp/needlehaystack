"""Unit tests for configuration schema and presets."""
from __future__ import annotations
import pytest
from pydantic import ValidationError
from haystackbench.config.schema import (
    ExperimentConfig, ModelConfig, NeedleConfig, HaystackConfig,
    ScoringConfig, TaskType, ScoringMethod, NeedleType, HaystackSource,
)
from haystackbench.config.presets import get_preset, list_presets, PRESET_REGISTRY


class TestModelConfig:
    def test_valid_provider(self):
        mc = ModelConfig(provider="anthropic", model="claude-3-5-haiku-20241022")
        assert mc.provider == "anthropic"

    def test_invalid_provider_raises(self):
        with pytest.raises(ValidationError, match="Provider must be one of"):
            ModelConfig(provider="invalid_provider", model="some-model")

    def test_default_temperature(self):
        mc = ModelConfig(provider="openai", model="gpt-4o")
        assert mc.temperature == 0.0

    def test_custom_temperature(self):
        mc = ModelConfig(provider="openai", model="gpt-4o", temperature=0.7)
        assert mc.temperature == 0.7


class TestExperimentConfig:
    def test_default_config(self):
        config = ExperimentConfig(
            name="Test",
            models=[ModelConfig(provider="anthropic", model="claude-3-5-haiku-20241022")],
        )
        assert config.name == "Test"
        assert config.task_type == TaskType.S_RT

    def test_context_lengths_deduped_sorted(self):
        config = ExperimentConfig(
            name="Test",
            context_lengths=[8192, 4096, 4096, 32768],
        )
        assert config.context_lengths == [4096, 8192, 32768]

    def test_context_length_too_small_raises(self):
        with pytest.raises(ValidationError, match="at least 256"):
            ExperimentConfig(name="Test", context_lengths=[100])

    def test_depth_percents_deduped_sorted(self):
        config = ExperimentConfig(
            name="Test",
            depth_percents=[1.0, 0.0, 0.5, 0.5],
        )
        assert config.depth_percents == [0.0, 0.5, 1.0]

    def test_depth_percent_out_of_range_raises(self):
        with pytest.raises(ValidationError, match="must be in"):
            ExperimentConfig(name="Test", depth_percents=[0.5, 1.5])

    def test_total_cells_calculation(self):
        config = ExperimentConfig(
            name="Test",
            context_lengths=[4096, 8192],
            depth_percents=[0.0, 0.5, 1.0],
            num_needles=[1],
            trials_per_cell=2,
            models=[
                ModelConfig(provider="anthropic", model="claude-3-5-haiku-20241022"),
                ModelConfig(provider="openai", model="gpt-4o"),
            ],
        )
        # 2 ctx × 3 depths × 1 needle × 2 trials × 2 models = 24
        assert config.total_cells == 24

    def test_yaml_round_trip(self):
        import yaml
        config = ExperimentConfig(
            name="YAML Test",
            task_type=TaskType.M_RT,
            context_lengths=[4096, 8192],
            depth_percents=[0.0, 1.0],
        )
        yaml_str = yaml.dump(config.model_dump(mode="json"))
        loaded = ExperimentConfig(**yaml.safe_load(yaml_str))
        assert loaded.name == "YAML Test"
        assert loaded.task_type == TaskType.M_RT


class TestPresets:
    def test_quick_preset(self):
        config = get_preset("quick")
        assert isinstance(config, ExperimentConfig)
        assert config.trials_per_cell == 1

    def test_standard_preset(self):
        config = get_preset("standard")
        assert len(config.context_lengths) >= 5

    def test_full_preset_has_3_trials(self):
        config = get_preset("full")
        assert config.trials_per_cell == 3

    def test_needlebench_32k(self):
        config = get_preset("needlebench_32k")
        assert max(config.context_lengths) == 32000

    def test_needlebench_128k(self):
        config = get_preset("needlebench_128k")
        assert max(config.context_lengths) == 128000

    def test_preset_returns_copy(self):
        config1 = get_preset("quick")
        config2 = get_preset("quick")
        config1.name = "Modified"
        assert config2.name != "Modified", "Presets should return independent copies"

    def test_unknown_preset_raises(self):
        with pytest.raises(ValueError, match="Unknown preset"):
            get_preset("nonexistent_preset")

    def test_list_presets(self):
        presets = list_presets()
        names = [p["name"] for p in presets]
        assert any("quick" in n.lower() or "Quick" in n for n in names)

    def test_all_preset_names_valid(self):
        for name in PRESET_REGISTRY:
            config = get_preset(name)
            assert isinstance(config, ExperimentConfig)
