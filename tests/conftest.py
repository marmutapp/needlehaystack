"""Pytest configuration and shared fixtures."""
from __future__ import annotations
import pytest


@pytest.fixture
def sample_haystack_text() -> str:
    """Return a multi-paragraph text for testing injection."""
    paragraphs = [
        f"This is paragraph {i}. It discusses topic {i} with relevant detail about subject {i}."
        for i in range(50)
    ]
    return "\n\n".join(paragraphs)


@pytest.fixture
def needle_factory():
    """Return a seeded NeedleFactory for reproducible tests."""
    from haystackbench.core.needle import NeedleFactory
    return NeedleFactory(seed=42)


@pytest.fixture
def evaluator():
    """Return an Evaluator instance."""
    from haystackbench.core.evaluator import Evaluator
    return Evaluator()


@pytest.fixture
def injector():
    """Return an Injector instance."""
    from haystackbench.core.injector import Injector
    return Injector()
