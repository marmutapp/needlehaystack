"""Custom needle configuration example.

Shows how to use template-based needles and configure the haystack.
"""
from __future__ import annotations
import asyncio
from haystackbench.core.needle import NeedleFactory
from haystackbench.core.haystack import HaystackBuilder
from haystackbench.core.injector import Injector


def demo_needle_types() -> None:
    print("=== Needle Type Demo ===\n")
    factory = NeedleFactory(seed=42)

    # Synthetic abstract needles
    print("1. Synthetic Abstract Needles:")
    for needle in factory.generate_batch(3):
        print(f"   {needle.text}")
        print(f"   → Query for: '{needle.attribute}' of '{needle.entity}' = '{needle.value}'")
    print()

    # Numeric needles for M-RS
    print("2. Numeric Needles (for M-RS reasoning):")
    numeric = factory.generate_numeric_batch(3)
    values = [int(n.value) for n in numeric]
    print(f"   Needles: {[n.text for n in numeric]}")
    print(f"   Expected sum: {sum(values)}")
    print()

    # Key-value needles
    print("3. Key-Value Needles:")
    kv_pairs = factory.generate_kv_pairs(3)
    for kv in kv_pairs:
        print(f"   {kv.text} → key='{kv.key}', value='{kv.value}'")
    print()

    # Relational needles for ATC
    print("4. Relational Needles (for ATC):")
    needle_set = factory.generate_relational_chain(hop_depth=3, structure="chain")
    for rel in needle_set.needles:
        print(f"   {rel.text}")
    print(f"   Query: Who is the {needle_set.query_relationship} of {needle_set.query_entity}?")
    print(f"   Answer: {needle_set.answer_entity}")
    print()

    # Conflicting needles
    print("5. Conflicting Needles (for bias testing):")
    a, b = factory.generate_conflicting_pair()
    print(f"   Needle A: {a.text}")
    print(f"   Needle B: {b.text}")
    print(f"   (Both about the same entity-attribute pair with different values)")


def demo_haystack() -> None:
    print("\n=== Haystack Demo ===\n")
    builder = HaystackBuilder()

    haystack = builder.build(target_tokens=2048, source="paul_graham")
    print(f"Built haystack: {haystack.token_count:,} tokens, {haystack.word_count:,} words")
    print(f"Source: {haystack.source}")
    print(f"Preview: {haystack.text[:200]}...")


def demo_injection() -> None:
    print("\n=== Injection Demo ===\n")
    factory = NeedleFactory(seed=42)
    builder = HaystackBuilder()
    injector = Injector()

    needle = factory.generate_single(entity="Planet Zyrx", value="847")
    haystack = builder.build(target_tokens=1000, source="paul_graham")

    for depth in [0.0, 0.25, 0.5, 0.75, 1.0]:
        doc = injector.inject(haystack, needle, depth=depth, target_tokens=1000)
        needle_pos = doc.text.find(needle.text)
        actual_depth = needle_pos / len(doc.text)
        print(f"  Requested depth {depth:.0%} → actual character position {actual_depth:.0%}")


if __name__ == "__main__":
    demo_needle_types()
    demo_haystack()
    demo_injection()
