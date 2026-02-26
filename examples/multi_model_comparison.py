"""Multi-model comparison example.

Runs S-RT evaluation on multiple models and generates a comparison heatmap.
"""
from __future__ import annotations
import asyncio
import os
from pathlib import Path


async def main() -> None:
    from haystackbench import TestRunner, get_preset
    from haystackbench.config.schema import ModelConfig
    from haystackbench.providers import build_providers_from_config
    from haystackbench.storage import ResultStore, ResponseCache, CredentialStore
    from haystackbench.viz import generate_html_report

    config = get_preset("standard")
    config.name = "Claude vs GPT-4o Comparison"
    config.models = [
        ModelConfig(provider="anthropic", model="claude-3-5-haiku-20241022"),
        ModelConfig(provider="openai", model="gpt-4o-mini"),
    ]

    credential_store = CredentialStore()
    providers = build_providers_from_config(config.models, credential_store)

    if not providers:
        print("No providers configured. Run: haystackbench setup")
        return

    store = ResultStore()
    await store.init_db()
    runner = TestRunner(storage=store, cache=ResponseCache())

    print(f"Running {config.total_cells} cells across {len(config.models)} models...")
    result = await runner.run_experiment(config=config, providers=providers)

    print(f"\nResults saved: {result.experiment_id}")
    print(f"Accuracy by model:")
    for model_cfg in config.models:
        model_results = result.results_for_model(model_cfg.model)
        if model_results:
            acc = sum(r.score for r in model_results) / len(model_results)
            print(f"  {model_cfg.model}: {acc:.1%}")

    # Export HTML report
    exp = await store.load_experiment(result.experiment_id)
    raw_results = await store.load_results(result.experiment_id)
    report_path = Path(f"comparison_report_{result.experiment_id[:8]}.html")
    generate_html_report(exp, raw_results, report_path)
    print(f"\nHTML report: {report_path}")


if __name__ == "__main__":
    asyncio.run(main())
