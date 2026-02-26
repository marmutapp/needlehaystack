"""Unit tests for needle generation."""
from __future__ import annotations
import pytest
from haystackbench.core.needle import NeedleFactory, Needle, KVNeedle


class TestNeedleFactory:
    def test_generate_single_returns_needle(self):
        factory = NeedleFactory(seed=42)
        needle = factory.generate_single()
        assert isinstance(needle, Needle)
        assert len(needle.text) > 10
        assert needle.entity
        assert needle.attribute
        assert needle.value
        assert needle.value in needle.text

    def test_generate_single_with_fixed_entity(self):
        factory = NeedleFactory(seed=42)
        needle = factory.generate_single(entity="Planet Zyrx", attribute="mass", value="42")
        assert "Planet Zyrx" in needle.text
        assert "42" in needle.text
        assert needle.entity == "Planet Zyrx"
        assert needle.value == "42"

    def test_generate_batch_returns_correct_count(self):
        factory = NeedleFactory(seed=42)
        needles = factory.generate_batch(5)
        assert len(needles) == 5
        assert all(isinstance(n, Needle) for n in needles)

    def test_generate_batch_unique_entities(self):
        factory = NeedleFactory(seed=42)
        needles = factory.generate_batch(10, ensure_unique=True)
        pairs = [(n.entity, n.attribute) for n in needles]
        assert len(set(pairs)) == len(pairs), "All entity-attribute pairs should be unique"

    def test_generate_numeric_batch(self):
        factory = NeedleFactory(seed=42)
        needles = factory.generate_numeric_batch(5)
        assert len(needles) == 5
        for n in needles:
            # Values should all be parseable as integers
            int(n.value)

    def test_generate_numeric_batch_shared_attribute(self):
        factory = NeedleFactory(seed=42)
        needles = factory.generate_numeric_batch(5, attribute="test_attr")
        attrs = {n.attribute for n in needles}
        assert len(attrs) == 1, "All needles should share the same attribute"
        assert "test_attr" in attrs

    def test_generate_kv_pairs(self):
        factory = NeedleFactory(seed=42)
        kv_needles = factory.generate_kv_pairs(5)
        assert len(kv_needles) == 5
        for kv in kv_needles:
            assert isinstance(kv, KVNeedle)
            assert kv.key.startswith("kv_")
            assert kv.value in kv.text
            assert kv.key in kv.text

    def test_generate_kv_pairs_unique_keys(self):
        factory = NeedleFactory(seed=42)
        kv_needles = factory.generate_kv_pairs(20)
        keys = [kv.key for kv in kv_needles]
        assert len(set(keys)) == len(keys), "All keys should be unique"

    def test_generate_relational_chain(self):
        factory = NeedleFactory(seed=42)
        needle_set = factory.generate_relational_chain(hop_depth=3, structure="chain")
        assert needle_set.hop_depth == 3
        assert needle_set.structure == "chain"
        assert len(needle_set.needles) == 3
        assert needle_set.query_entity
        assert needle_set.answer_entity
        assert needle_set.query_entity != needle_set.answer_entity

    def test_generate_relational_chain_2hop(self):
        factory = NeedleFactory(seed=42)
        needle_set = factory.generate_relational_chain(hop_depth=2)
        assert len(needle_set.needles) == 2

    def test_generate_relational_tree(self):
        factory = NeedleFactory(seed=42)
        needle_set = factory.generate_relational_chain(hop_depth=2, structure="tree")
        assert needle_set.structure == "tree"
        assert len(needle_set.needles) > 0

    def test_generate_conflicting_pair(self):
        factory = NeedleFactory(seed=42)
        a, b = factory.generate_conflicting_pair()
        assert isinstance(a, Needle)
        assert isinstance(b, Needle)
        assert a.entity == b.entity
        assert a.attribute == b.attribute
        assert a.value != b.value, "Conflicting needles must have different values"

    def test_seed_reproducibility(self):
        factory1 = NeedleFactory(seed=123)
        factory2 = NeedleFactory(seed=123)
        n1 = factory1.generate_single()
        n2 = factory2.generate_single()
        assert n1.text == n2.text, "Same seed should produce same needle"

    def test_different_seeds_produce_different_needles(self):
        factory1 = NeedleFactory(seed=1)
        factory2 = NeedleFactory(seed=2)
        n1 = factory1.generate_single()
        n2 = factory2.generate_single()
        # Very likely to differ (not guaranteed but practically always true)
        assert n1.text != n2.text or n1.value != n2.value

    def test_needle_expected_answer(self):
        factory = NeedleFactory(seed=42)
        needle = factory.generate_single(value="12345")
        assert needle.expected_answer == "12345"

    def test_generate_batch_large(self):
        factory = NeedleFactory(seed=42)
        needles = factory.generate_batch(50, ensure_unique=True)
        assert len(needles) == 50
