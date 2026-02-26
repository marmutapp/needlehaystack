"""HaystackBench — A comprehensive NIAH evaluation framework for LLMs.

Quick start::

    from haystackbench import run_experiment
    from haystackbench.config import ExperimentConfig, get_preset

    config = get_preset("quick")
    config.models = [{"provider": "anthropic", "model": "claude-3-5-haiku-20241022"}]
    results = await run_experiment(config)
"""

__version__ = "0.1.0"
__author__ = "HaystackBench Contributors"
__license__ = "MIT"

from haystackbench.core.runner import TestRunner
from haystackbench.config.schema import ExperimentConfig
from haystackbench.config.presets import get_preset

__all__ = [
    "__version__",
    "TestRunner",
    "ExperimentConfig",
    "get_preset",
]
