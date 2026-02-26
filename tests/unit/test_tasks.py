"""Unit tests for task implementations."""
from __future__ import annotations
import pytest
from haystackbench.config.schema import ExperimentConfig, NeedleConfig, TaskType
from haystackbench.core.needle import NeedleFactory
from haystackbench.core.injector import Injector
from haystackbench.tasks import get_task, TASK_REGISTRY


def make_config(**kwargs) -> ExperimentConfig:
    defaults = {
        "name": "Test",
        "context_lengths": [4096],
        "depth_percents": [0.5],
    }
    defaults.update(kwargs)
    return ExperimentConfig(**defaults)


class TestTaskRegistry:
    def test_get_task_s_rt(self):
        config = make_config(task_type=TaskType.S_RT)
        task = get_task("s_rt", config)
        from haystackbench.tasks.single_retrieval import SingleRetrievalTask
        assert isinstance(task, SingleRetrievalTask)

    def test_get_task_m_rt(self):
        config = make_config(task_type=TaskType.M_RT)
        task = get_task("m_rt", config)
        from haystackbench.tasks.multi_retrieval import MultiRetrievalTask
        assert isinstance(task, MultiRetrievalTask)

    def test_get_task_atc(self):
        config = make_config(task_type=TaskType.ATC)
        task = get_task("atc", config)
        from haystackbench.tasks.ancestral_trace import AncestralTraceTask
        assert isinstance(task, AncestralTraceTask)

    def test_get_task_unknown_raises(self):
        config = make_config()
        with pytest.raises(ValueError, match="Unknown task type"):
            get_task("invalid_task", config)

    def test_all_task_types_registered(self):
        expected = {"s_rt", "m_rt", "m_rs", "atc", "counting", "key_value", "conflicting"}
        assert expected <= set(TASK_REGISTRY.keys())


class TestSingleRetrievalTask:
    def setup_method(self):
        self.config = make_config(task_type=TaskType.S_RT)
        self.task = get_task("s_rt", self.config)
        self.factory = NeedleFactory(seed=42)
        self.injector = Injector()

    def test_generate_needles_single(self):
        needles, expected = self.task.generate_needles(self.factory, 1)
        assert len(needles) == 1
        assert isinstance(expected, str)
        assert expected == needles[0].value

    def test_build_prompt_contains_entity(self):
        needles, _ = self.task.generate_needles(self.factory, 1)
        from haystackbench.core.haystack import Haystack
        from haystackbench.core.injector import InjectedDocument
        doc = InjectedDocument(text="Sample document text.", token_count=4, context_length=10)
        prompt = self.task.build_prompt(doc, needles)
        assert needles[0].entity in prompt
        assert needles[0].attribute in prompt

    def test_system_prompt_is_string(self):
        sp = self.task.build_system_prompt()
        assert isinstance(sp, str)
        assert len(sp) > 10

    def test_default_scoring_method(self):
        assert self.task.default_scoring_method == "substring"

    def test_compute_depths_single_needle(self):
        depths = self.task.compute_depths(self.injector, 1, 0.5)
        assert depths == [0.5]


class TestMultiRetrievalTask:
    def setup_method(self):
        self.config = make_config(task_type=TaskType.M_RT)
        self.task = get_task("m_rt", self.config)
        self.factory = NeedleFactory(seed=42)

    def test_generate_needles_multiple(self):
        needles, expected = self.task.generate_needles(self.factory, 3)
        assert len(needles) == 3
        assert isinstance(expected, list)
        assert len(expected) == 3

    def test_expected_values_match_needles(self):
        needles, expected = self.task.generate_needles(self.factory, 3)
        for needle, exp_val in zip(needles, expected):
            assert needle.value == exp_val


class TestAncestralTraceTask:
    def setup_method(self):
        needle_config = NeedleConfig(atc_hop_depth=3, atc_structure="chain")
        self.config = make_config(task_type=TaskType.ATC, needle_config=needle_config)
        self.task = get_task("atc", self.config)
        self.factory = NeedleFactory(seed=42)

    def test_generate_needles_for_atc(self):
        needles, expected = self.task.generate_needles(self.factory, 3)
        assert len(needles) == 3
        assert isinstance(expected, str)

    def test_system_prompt_contains_reasoning(self):
        sp = self.task.build_system_prompt()
        assert "reason" in sp.lower() or "logic" in sp.lower()
