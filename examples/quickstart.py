"""HaystackBench quickstart example.

Demonstrates running a minimal S-RT experiment with one model.
"""
from __future__ import annotations
import asyncio
import os


async def main() -> None:
    from haystackbench import TestRunner, get_preset
    from haystackbench.config.schema import ModelConfig
    from haystackbench.providers import get_provider
    from haystackbench.storage import ResultStore, ResponseCache

    print("HaystackBench — Quickstart Example")
    print("=" * 40)

    # 1. Get the 'quick' preset (3 context lengths × 5 depths × 1 trial)
    config = get_preset("quick")
    config.name = "Quickstart Example"
    config.models = [
        ModelConfig(
            provider="anthropic",
            model="claude-3-5-haiku-20241022",
            temperature=0.0,
        )
    ]

    print(f"Task type: {config.task_type}")
    print(f"Context lengths: {config.context_lengths}")
    print(f"Depth positions: {[f'{d:.0%}' for d in config.depth_percents]}")
    print(f"Total cells: {config.total_cells}")
    print()

    # 2. Set up storage and cache
    store = ResultStore()
    await store.init_db()
    cache = ResponseCache()

    # 3. Initialize the provider (reads ANTHROPIC_API_KEY from environment)
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("ERROR: Set ANTHROPIC_API_KEY environment variable to run this example.")
        return

    provider = get_provider("anthropic", api_key=api_key)

    # 4. Run the experiment
    runner = TestRunner(storage=store, cache=cache)

    print("Running experiment...")
    result = await runner.run_experiment(
        config=config,
        providers={"anthropic": provider},
        progress_callback=lambda e: print(
            f"  [{e.completed_cells}/{e.total_cells}] "
            f"{'✓' if e.current_result and e.current_result.is_correct else '✗'} "
            f"ctx={e.current_result.context_length if e.current_result else '?'} "
            f"depth={e.current_result.depth_percent:.0%} if e.current_result else '?'"
        ) if e.current_result else None,
    )

    # 5. Show results
    print()
    print(f"Experiment ID: {result.experiment_id}")
    print(f"Overall accuracy: {result.overall_accuracy:.1%}")
    print(f"Correct cells: {result.cells_correct}/{result.total_cells}")
    print(f"Elapsed: {result.total_elapsed_seconds:.1f}s")
    print()
    print("Generate heatmap:")
    print(f"  haystackbench results plot {result.experiment_id}")
    print()
    print("Export HTML report:")
    print(f"  haystackbench results export {result.experiment_id} --format html")


if __name__ == "__main__":
    asyncio.run(main())
