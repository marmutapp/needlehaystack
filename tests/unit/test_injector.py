"""Unit tests for needle injection."""
from __future__ import annotations
import pytest
from haystackbench.core.haystack import Haystack, count_tokens
from haystackbench.core.injector import Injector, InjectedDocument
from haystackbench.core.needle import NeedleFactory


def make_haystack(text: str) -> Haystack:
    return Haystack(
        text=text,
        token_count=count_tokens(text),
        source="test",
    )


def make_needle(text: str = "The value of TestEntity is 42.", value: str = "42"):
    factory = NeedleFactory(seed=42)
    return factory.generate_single(entity="TestEntity", attribute="value", value=value)


LONG_HAYSTACK_TEXT = "\n\n".join([
    f"This is paragraph {i}. It contains some background text about topic {i}."
    for i in range(100)
])


class TestInjector:
    def test_inject_single_needle_at_midpoint(self):
        injector = Injector()
        haystack = make_haystack(LONG_HAYSTACK_TEXT)
        needle = make_needle()
        doc = injector.inject(haystack, needle, depth=0.5, target_tokens=4096)
        assert isinstance(doc, InjectedDocument)
        assert needle.text in doc.text
        assert len(doc.injection_points) == 1

    def test_inject_at_depth_0(self):
        injector = Injector()
        haystack = make_haystack(LONG_HAYSTACK_TEXT)
        needle = make_needle()
        doc = injector.inject(haystack, needle, depth=0.0, target_tokens=2048)
        assert needle.text in doc.text
        # Needle should appear near the beginning
        idx = doc.text.find(needle.text)
        assert idx < len(doc.text) * 0.3, "Depth 0 needle should be near the start"

    def test_inject_at_depth_1(self):
        injector = Injector()
        haystack = make_haystack(LONG_HAYSTACK_TEXT)
        needle = make_needle()
        doc = injector.inject(haystack, needle, depth=1.0, target_tokens=2048)
        assert needle.text in doc.text
        idx = doc.text.find(needle.text)
        assert idx > len(doc.text) * 0.5, "Depth 1.0 needle should be near the end"

    def test_inject_multiple_needles(self):
        injector = Injector()
        haystack = make_haystack(LONG_HAYSTACK_TEXT)
        factory = NeedleFactory(seed=42)
        needles = factory.generate_batch(3)
        depths = [0.1, 0.5, 0.9]
        doc = injector.inject_multiple(haystack, needles, depths, target_tokens=4096)
        assert len(doc.injection_points) == 3
        for needle in needles:
            assert needle.text in doc.text

    def test_inject_mismatched_lengths_raises(self):
        injector = Injector()
        haystack = make_haystack(LONG_HAYSTACK_TEXT)
        factory = NeedleFactory(seed=42)
        needles = factory.generate_batch(2)
        with pytest.raises(ValueError, match="same length"):
            injector.inject_multiple(haystack, needles, [0.5], target_tokens=2048)

    def test_invalid_depth_raises(self):
        injector = Injector()
        haystack = make_haystack(LONG_HAYSTACK_TEXT)
        needle = make_needle()
        with pytest.raises(ValueError, match="Depth must be"):
            injector.inject(haystack, needle, depth=1.5, target_tokens=2048)

    def test_inject_negative_depth_raises(self):
        injector = Injector()
        haystack = make_haystack(LONG_HAYSTACK_TEXT)
        needle = make_needle()
        with pytest.raises(ValueError, match="Depth must be"):
            injector.inject(haystack, needle, depth=-0.1, target_tokens=2048)

    def test_injected_document_has_metadata(self):
        injector = Injector()
        haystack = make_haystack(LONG_HAYSTACK_TEXT)
        needle = make_needle()
        doc = injector.inject(haystack, needle, depth=0.5, target_tokens=2048)
        assert doc.haystack_source == "test"
        assert doc.context_length == 2048

    def test_compute_depths_uniform_single(self):
        injector = Injector()
        depths = injector.compute_depths_uniform(1)
        assert depths == [0.5]

    def test_compute_depths_uniform_multiple(self):
        injector = Injector()
        depths = injector.compute_depths_uniform(3)
        assert len(depths) == 3
        assert all(0.0 <= d <= 1.0 for d in depths)
        assert depths == sorted(depths)

    def test_compute_depths_bookends(self):
        injector = Injector()
        depths = injector.compute_depths_bookends(4)
        assert len(depths) == 4
        assert depths[0] < 0.2, "First needle should be near start"
        assert depths[-1] > 0.8, "Last needle should be near end"

    def test_compute_depths_random_seeded(self):
        injector = Injector()
        d1 = injector.compute_depths_random(5, seed=42)
        d2 = injector.compute_depths_random(5, seed=42)
        assert d1 == d2, "Same seed should produce same depths"

    def test_inject_relational(self):
        from haystackbench.core.needle import RelationalNeedle
        injector = Injector()
        needles = [
            RelationalNeedle(subject="Alice", predicate="is the parent of", obj="Bob", text="Alice is the parent of Bob."),
            RelationalNeedle(subject="Bob", predicate="is the parent of", obj="Charlie", text="Bob is the parent of Charlie."),
        ]
        doc = injector.inject_relational(needles, shuffle=False)
        assert "Alice" in doc.text
        assert "Bob" in doc.text
        assert "Charlie" in doc.text
        assert len(doc.injection_points) == 2
