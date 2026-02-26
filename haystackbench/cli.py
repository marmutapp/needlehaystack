"""HaystackBench command-line interface.

Usage examples:
    haystackbench setup
    haystackbench models list
    haystackbench run s-rt --model claude-3-5-sonnet-20241022 --provider anthropic
    haystackbench run --config experiments/my_test.yaml
    haystackbench results show <experiment_id>
    haystackbench results plot <experiment_id>
    haystackbench results export <experiment_id> --format html
    haystackbench serve
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table
from rich import print as rprint

app = typer.Typer(
    name="haystackbench",
    help="HaystackBench — NIAH evaluation framework for LLMs",
    add_completion=True,
    rich_markup_mode="rich",
)

models_app = typer.Typer(name="models", help="Manage LLM provider credentials and models")
results_app = typer.Typer(name="results", help="View and export experiment results")
haystack_app = typer.Typer(name="haystack", help="Haystack utilities")
needle_app = typer.Typer(name="needle", help="Needle generation utilities")

app.add_typer(models_app)
app.add_typer(results_app)
app.add_typer(haystack_app)
app.add_typer(needle_app)

console = Console()
err_console = Console(stderr=True)


# ──────────────────────────────────────────────────────────────
# Version command
# ──────────────────────────────────────────────────────────────

@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    version: bool = typer.Option(False, "--version", "-V", help="Show version and exit"),
) -> None:
    """HaystackBench — A comprehensive NIAH evaluation framework for LLMs."""
    if version:
        from haystackbench import __version__
        console.print(f"haystackbench [bold cyan]{__version__}[/bold cyan]")
        raise typer.Exit()
    if ctx.invoked_subcommand is None:
        console.print(ctx.get_help())


# ──────────────────────────────────────────────────────────────
# Setup
# ──────────────────────────────────────────────────────────────

@app.command("setup")
def setup_credentials() -> None:
    """[bold]Interactive credential setup[/bold] — stores API keys securely in OS keyring."""
    from haystackbench.storage.credentials import CredentialStore, _ENV_VAR_MAP

    console.print(Panel.fit(
        "[bold blue]HaystackBench Setup[/bold blue]\n"
        "API keys are stored securely in your OS keyring (Keychain/CredMan/Secret Service).\n"
        "Press Enter to skip a provider.",
        title="Credential Setup",
    ))

    store = CredentialStore()
    providers = list(_ENV_VAR_MAP.keys())

    for provider in providers:
        current = store.load(provider)
        status = "[green]✓ configured[/green]" if current else "[dim]not set[/dim]"
        console.print(f"\n[bold]{provider.title()}[/bold] {status}")

        key = typer.prompt(
            f"  {provider.title()} API key",
            default="",
            hide_input=True,
            show_default=False,
        )
        if key.strip():
            try:
                store.save(provider, key.strip())
                console.print(f"  [green]✓ Saved {provider} credentials[/green]")
            except Exception as e:
                err_console.print(f"  [red]Error saving: {e}[/red]")

    console.print("\n[green]Setup complete![/green] Run [bold]haystackbench models list[/bold] to verify.")


# ──────────────────────────────────────────────────────────────
# Models commands
# ──────────────────────────────────────────────────────────────

@models_app.command("list")
def models_list(
    provider: Optional[str] = typer.Argument(None, help="Filter by provider name"),
) -> None:
    """List all available models and their connection status."""
    from haystackbench.providers import PROVIDER_REGISTRY
    from haystackbench.storage.credentials import CredentialStore

    store = CredentialStore()
    table = Table(title="Available Models", show_lines=True)
    table.add_column("Provider", style="bold cyan", width=12)
    table.add_column("Model ID", style="white")
    table.add_column("Max Context", justify="right")
    table.add_column("Cost (in/out per 1M)", justify="right")
    table.add_column("Status", justify="center")

    filter_providers = [provider] if provider else list(PROVIDER_REGISTRY.keys())

    for pname in filter_providers:
        if pname not in PROVIDER_REGISTRY:
            err_console.print(f"[red]Unknown provider: {pname}[/red]")
            continue

        has_creds = store.has_credentials(pname)
        status = "[green]✓ connected[/green]" if has_creds else "[dim]no key[/dim]"

        try:
            p = PROVIDER_REGISTRY[pname]()
            for m in p.list_models():
                cost_str = f"${m.cost_per_1m_prompt:.2f} / ${m.cost_per_1m_completion:.2f}"
                table.add_row(
                    pname,
                    m.model_id,
                    f"{m.max_context_tokens:,}",
                    cost_str,
                    status,
                )
        except Exception as e:
            table.add_row(pname, f"[red]{e}[/red]", "", "", "[red]error[/red]")

    console.print(table)


@models_app.command("test")
def models_test(
    provider: str = typer.Argument(..., help="Provider name to test"),
) -> None:
    """Test credentials and connectivity for a provider."""
    from haystackbench.providers import get_provider
    from haystackbench.storage.credentials import CredentialStore

    store = CredentialStore()
    api_key = store.load(provider)

    with console.status(f"Testing {provider} connection..."):
        try:
            p = get_provider(provider, api_key=api_key)
            valid = p.validate_credentials()
            if valid:
                models = p.list_models()
                console.print(f"[green]✓ {provider} connected[/green] — {len(models)} models available")
            else:
                console.print(f"[red]✗ {provider} credentials invalid[/red]")
                raise typer.Exit(1)
        except Exception as e:
            console.print(f"[red]✗ {provider} connection failed: {e}[/red]")
            raise typer.Exit(1)


# ──────────────────────────────────────────────────────────────
# Run commands
# ──────────────────────────────────────────────────────────────

@app.command("run")
def run_experiment(
    task: Optional[str] = typer.Argument(None, help="Task type: s-rt, m-rt, m-rs, atc, counting, key-value, conflicting"),
    config_file: Optional[Path] = typer.Option(None, "--config", "-c", help="YAML config file"),
    provider: str = typer.Option("anthropic", "--provider", "-p", help="LLM provider"),
    model: str = typer.Option("claude-3-5-haiku-20241022", "--model", "-m", help="Model ID"),
    context_lengths: str = typer.Option("4096,8192,32768", "--context-lengths", help="Comma-separated token lengths"),
    depths: str = typer.Option("0,25,50,75,100", "--depths", help="Comma-separated depth percentages (0-100)"),
    num_needles: int = typer.Option(1, "--num-needles", "-n", help="Number of needles"),
    trials: int = typer.Option(1, "--trials", "-t", help="Trials per cell"),
    concurrency: int = typer.Option(5, "--concurrency", help="Max concurrent API calls"),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Output directory for results"),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip cost confirmation prompt"),
    preset: Optional[str] = typer.Option(None, "--preset", help="Named preset (quick, standard, full)"),
) -> None:
    """Run a NIAH experiment.

    Examples:

        haystackbench run s-rt --model gpt-4o --provider openai

        haystackbench run --config experiments/my_test.yaml

        haystackbench run s-rt --preset quick --model claude-3-5-haiku-20241022
    """
    asyncio.run(_run_experiment_async(
        task=task, config_file=config_file, provider=provider, model=model,
        context_lengths=context_lengths, depths=depths, num_needles=num_needles,
        trials=trials, concurrency=concurrency, output=output, yes=yes, preset=preset,
    ))


async def _run_experiment_async(
    task: Optional[str],
    config_file: Optional[Path],
    provider: str,
    model: str,
    context_lengths: str,
    depths: str,
    num_needles: int,
    trials: int,
    concurrency: int,
    output: Optional[Path],
    yes: bool,
    preset: Optional[str],
) -> None:
    from haystackbench.config.schema import ExperimentConfig, ModelConfig, TaskType
    from haystackbench.config.presets import get_preset
    from haystackbench.core.runner import TestRunner, ProgressEvent
    from haystackbench.providers import build_providers_from_config
    from haystackbench.storage.credentials import CredentialStore
    from haystackbench.storage.results import ResultStore
    from haystackbench.storage.cache import ResponseCache

    # Load or build config
    if config_file:
        import yaml
        with open(config_file) as f:
            data = yaml.safe_load(f)
        config = ExperimentConfig(**data)
    elif preset:
        config = get_preset(preset)
        config.models = [ModelConfig(provider=provider, model=model)]
        config.max_concurrency = concurrency
    elif task:
        task_map = {
            "s-rt": TaskType.S_RT, "m-rt": TaskType.M_RT, "m-rs": TaskType.M_RS,
            "atc": TaskType.ATC, "counting": TaskType.COUNTING,
            "key-value": TaskType.KEY_VALUE, "conflicting": TaskType.CONFLICTING,
        }
        task_type = task_map.get(task.lower())
        if not task_type:
            err_console.print(f"[red]Unknown task: {task}. Choose: {', '.join(task_map.keys())}[/red]")
            raise typer.Exit(1)

        ctx_lengths = [int(x.strip()) for x in context_lengths.split(",")]
        depth_percents = [int(x.strip()) / 100 for x in depths.split(",")]

        config = ExperimentConfig(
            name=f"{task.upper()} — {model}",
            task_type=task_type,
            context_lengths=ctx_lengths,
            depth_percents=depth_percents,
            num_needles=[num_needles],
            trials_per_cell=trials,
            models=[ModelConfig(provider=provider, model=model)],
            max_concurrency=concurrency,
        )
    else:
        err_console.print("[red]Must specify a task type or --config file.[/red]")
        raise typer.Exit(1)

    # Cost estimate
    store = CredentialStore()
    result_store = ResultStore()
    await result_store.init_db()
    cache = ResponseCache()
    runner = TestRunner(storage=result_store, cache=cache)

    estimate = await runner.estimate_cost(config)
    console.print(Panel.fit(
        f"[bold]Experiment:[/bold] {config.name}\n"
        f"[bold]Task:[/bold] {config.task_type}\n"
        f"[bold]Models:[/bold] {', '.join(f'{m.provider}/{m.model}' for m in config.models)}\n"
        f"[bold]Grid:[/bold] {len(config.context_lengths)} lengths × {len(config.depth_percents)} depths × "
        f"{config.trials_per_cell} trials\n"
        f"[bold]Total cells:[/bold] {estimate.total_cells}\n"
        f"[bold]Estimated cost:[/bold] [yellow]${estimate.estimated_cost_usd:.4f} USD[/yellow]",
        title="Experiment Summary",
    ))

    if not yes:
        confirmed = typer.confirm("Proceed with experiment?", default=True)
        if not confirmed:
            raise typer.Exit()

    # Set up progress display
    providers_map = build_providers_from_config(config.models, store)
    total_cells = estimate.total_cells

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TaskProgressColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=console,
    ) as progress:
        prog_task = progress.add_task("[cyan]Running experiment...", total=total_cells)

        def on_progress(event: ProgressEvent) -> None:
            progress.update(prog_task, completed=event.completed_cells)
            if event.current_result:
                r = event.current_result
                icon = "✓" if r.is_correct else "✗"
                color = "green" if r.is_correct else "red"
                progress.console.print(
                    f"  [{color}]{icon}[/{color}] {r.model} ctx={r.context_length} "
                    f"depth={r.depth_percent:.0%} score={r.score:.2f}",
                    highlight=False,
                )

        result = await runner.run_experiment(
            config=config,
            providers=providers_map,
            progress_callback=on_progress,
        )

    # Summary
    console.print()
    console.print(Panel.fit(
        f"[bold green]✓ Experiment complete![/bold green]\n"
        f"[bold]ID:[/bold] {result.experiment_id}\n"
        f"[bold]Overall Accuracy:[/bold] [cyan]{result.overall_accuracy:.1%}[/cyan]\n"
        f"[bold]Correct Cells:[/bold] {result.cells_correct}/{result.total_cells}\n"
        f"[bold]Elapsed:[/bold] {result.total_elapsed_seconds:.1f}s\n"
        f"[bold]Actual Cost:[/bold] ~${result.total_cost_usd:.4f} USD",
        title="Results",
    ))
    console.print(f"\nView results: [bold]haystackbench results show {result.experiment_id}[/bold]")
    console.print(f"Plot heatmap: [bold]haystackbench results plot {result.experiment_id}[/bold]")


# ──────────────────────────────────────────────────────────────
# Results commands
# ──────────────────────────────────────────────────────────────

@results_app.command("list")
def results_list() -> None:
    """List all experiments."""
    async def _list() -> None:
        from haystackbench.storage.results import ResultStore
        store = ResultStore()
        await store.init_db()
        experiments = await store.list_experiments()
        if not experiments:
            console.print("[dim]No experiments found. Run: haystackbench run s-rt[/dim]")
            return
        table = Table(title="Experiments", show_lines=True)
        table.add_column("ID", style="dim", width=20)
        table.add_column("Name")
        table.add_column("Status", justify="center")
        table.add_column("Progress", justify="right")
        table.add_column("Created")
        for exp in experiments:
            status_color = {"complete": "green", "running": "yellow", "failed": "red"}.get(exp["status"], "dim")
            table.add_row(
                exp["id"][:16] + "...",
                exp["name"],
                f"[{status_color}]{exp['status']}[/{status_color}]",
                f"{exp['completed_cells']}/{exp['total_cells']}",
                exp["created_at"][:19],
            )
        console.print(table)

    asyncio.run(_list())


@results_app.command("show")
def results_show(
    experiment_id: str = typer.Argument(..., help="Experiment ID"),
    detail: bool = typer.Option(False, "--detail", "-d", help="Show per-cell needle/response detail"),
) -> None:
    """Show a summary of experiment results."""
    async def _show() -> None:
        import json as _json
        from haystackbench.storage.results import ResultStore
        store = ResultStore()
        await store.init_db()
        exp = await store.load_experiment(experiment_id)
        if not exp:
            err_console.print(f"[red]Experiment not found: {experiment_id}[/red]")
            raise typer.Exit(1)
        results = await store.load_results(experiment_id)
        if not results:
            console.print("[dim]No results yet.[/dim]")
            return
        models = sorted({r["model"] for r in results})

        console.print(Panel.fit(
            f"[bold]Name:[/bold] {exp['name']}\n"
            f"[bold]Status:[/bold] {exp['status']}\n"
            f"[bold]Cells:[/bold] {exp['completed_cells']}/{exp['total_cells']}",
            title=f"Experiment {experiment_id[:16]}",
        ))

        # Summary table
        summary = Table(title="Summary by Model", show_lines=True)
        summary.add_column("Model")
        summary.add_column("Accuracy", justify="right")
        summary.add_column("Correct", justify="right")
        summary.add_column("Avg Latency", justify="right")
        summary.add_column("Tokens (in/out)", justify="right")
        for m in models:
            mr = [r for r in results if r["model"] == m]
            acc = sum(r["score"] for r in mr) / len(mr)
            correct = sum(1 for r in mr if r.get("is_correct"))
            avg_lat = sum(r.get("latency_ms", 0) for r in mr) / len(mr)
            avg_in = int(sum(r.get("prompt_tokens", 0) for r in mr) / len(mr))
            avg_out = int(sum(r.get("completion_tokens", 0) for r in mr) / len(mr))
            summary.add_row(
                m,
                f"{acc:.1%}",
                f"{correct}/{len(mr)}",
                f"{avg_lat:.0f}ms",
                f"{avg_in:,} / {avg_out:,}",
            )
        console.print(summary)

        # Per-cell detail table
        cell_table = Table(title="Per-Cell Results", show_lines=True)
        cell_table.add_column("ctx", justify="right")
        cell_table.add_column("depth", justify="right")
        cell_table.add_column("", justify="center")  # pass/fail icon
        cell_table.add_column("Needle (injected at)", no_wrap=False)
        cell_table.add_column("Expected", no_wrap=False)
        cell_table.add_column("Model Response", no_wrap=False)
        cell_table.add_column("Latency", justify="right")

        for r in sorted(results, key=lambda x: (x.get("context_length", 0), x.get("depth_percent", 0))):
            meta = {}
            if r.get("metadata_json"):
                try:
                    meta = _json.loads(r["metadata_json"])
                except Exception:
                    pass

            needles = meta.get("needle_texts", [])
            needle_str = " | ".join(needles) if needles else "[dim]n/a[/dim]"
            if len(needle_str) > 80:
                needle_str = needle_str[:77] + "…"

            depths_str = ", ".join(meta.get("actual_depths", []))
            needle_col = f"{needle_str}\n[dim]injected at: {depths_str}[/dim]" if depths_str else needle_str

            expected = meta.get("expected_answer", "[dim]n/a[/dim]")
            response = r.get("response_text", "") or ""
            if len(response) > 80:
                response = response[:77] + "…"

            icon = "[green]✓[/green]" if r.get("is_correct") else "[red]✗[/red]"
            ctx_k = f"{r.get('context_length', 0) // 1024}K"
            depth_pct = f"{r.get('depth_percent', 0):.0%}"
            lat = f"{r.get('latency_ms', 0)}ms"

            cell_table.add_row(ctx_k, depth_pct, icon, needle_col, expected, response, lat)

        console.print(cell_table)

        if detail:
            # Full detail dump for failures
            failures = [r for r in results if not r.get("is_correct")]
            if failures:
                console.print(f"\n[bold red]Failures ({len(failures)}):[/bold red]")
                for r in failures:
                    meta = {}
                    if r.get("metadata_json"):
                        try:
                            meta = _json.loads(r["metadata_json"])
                        except Exception:
                            pass
                    console.print(Panel(
                        f"[bold]ctx:[/bold] {r.get('context_length')}  "
                        f"[bold]depth:[/bold] {r.get('depth_percent'):.0%}  "
                        f"[bold]tokens:[/bold] {r.get('prompt_tokens'):,} in / {r.get('completion_tokens'):,} out\n\n"
                        f"[bold]Needle:[/bold] {chr(10).join(meta.get('needle_texts', ['n/a']))}\n\n"
                        f"[bold]Expected:[/bold] {meta.get('expected_answer', 'n/a')}\n\n"
                        f"[bold]Response:[/bold] {r.get('response_text', '')}\n\n"
                        f"[bold]Explanation:[/bold] {meta.get('evaluation_explanation', 'n/a')}",
                        title=f"[red]✗ {r.get('model')} ctx={r.get('context_length')} depth={r.get('depth_percent'):.0%}[/red]",
                        border_style="red",
                    ))

    asyncio.run(_show())


@results_app.command("plot")
def results_plot(
    experiment_id: str = typer.Argument(..., help="Experiment ID"),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Output PNG path"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Filter to specific model"),
) -> None:
    """Generate and display a heatmap for experiment results."""
    async def _plot() -> None:
        from haystackbench.storage.results import ResultStore
        from haystackbench.viz.heatmap import generate_heatmap

        store = ResultStore()
        await store.init_db()
        results = await store.load_results(experiment_id)
        if not results:
            err_console.print("[red]No results found.[/red]")
            raise typer.Exit(1)

        if model:
            results = [r for r in results if r["model"] == model]

        out_path = output or Path(f"heatmap_{experiment_id[:8]}.png")
        generate_heatmap(results, output_path=str(out_path))
        console.print(f"[green]✓ Heatmap saved to {out_path}[/green]")

    asyncio.run(_plot())


@results_app.command("export")
def results_export(
    experiment_id: str = typer.Argument(..., help="Experiment ID"),
    format: str = typer.Option("json", "--format", "-f", help="Format: json, csv, html"),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Output file path"),
) -> None:
    """Export experiment results to JSON, CSV, or HTML."""
    async def _export() -> None:
        from haystackbench.storage.results import ResultStore
        from haystackbench.viz.report import generate_html_report, export_csv

        store = ResultStore()
        await store.init_db()
        exp = await store.load_experiment(experiment_id)
        results = await store.load_results(experiment_id)

        if not exp:
            err_console.print(f"[red]Experiment not found: {experiment_id}[/red]")
            raise typer.Exit(1)

        if format == "json":
            out = output or Path(f"results_{experiment_id[:8]}.json")
            out.write_text(json.dumps(results, indent=2, default=str))
        elif format == "csv":
            out = output or Path(f"results_{experiment_id[:8]}.csv")
            out.write_text(export_csv(results))
        elif format == "html":
            out = output or Path(f"report_{experiment_id[:8]}.html")
            generate_html_report(exp, results, out)
        else:
            err_console.print(f"[red]Unknown format: {format}. Choose: json, csv, html[/red]")
            raise typer.Exit(1)

        console.print(f"[green]✓ Exported to {out}[/green]")

    asyncio.run(_export())


# ──────────────────────────────────────────────────────────────
# Haystack utilities
# ──────────────────────────────────────────────────────────────

@haystack_app.command("generate")
def haystack_generate(
    source: str = typer.Option("paul_graham", "--source", "-s", help="Source: paul_graham, wikipedia, arxiv, synthetic"),
    tokens: int = typer.Option(4096, "--tokens", "-t", help="Target token count"),
    preview: bool = typer.Option(False, "--preview", help="Print first 500 chars"),
) -> None:
    """Generate a haystack and optionally preview it."""
    from haystackbench.core.haystack import HaystackBuilder

    with console.status(f"Building {tokens:,}-token haystack from '{source}'..."):
        builder = HaystackBuilder()
        haystack = builder.build(target_tokens=tokens, source=source)

    console.print(f"[green]✓ Built haystack[/green]")
    console.print(f"  Source: {haystack.source}")
    console.print(f"  Tokens: {haystack.token_count:,}")
    console.print(f"  Words:  {haystack.word_count:,}")
    console.print(f"  Chars:  {haystack.char_count:,}")
    if preview:
        console.print(Panel(haystack.text[:500] + "...", title="Preview (first 500 chars)"))


# ──────────────────────────────────────────────────────────────
# Needle utilities
# ──────────────────────────────────────────────────────────────

@needle_app.command("generate")
def needle_generate(
    count: int = typer.Option(5, "--count", "-n", help="Number of needles"),
    needle_type: str = typer.Option("synthetic", "--type", "-t", help="Type: synthetic, kv, numeric"),
    preview: bool = typer.Option(True, "--preview/--no-preview", help="Print generated needles"),
) -> None:
    """Generate sample needles for preview."""
    from haystackbench.core.needle import NeedleFactory

    factory = NeedleFactory()
    if needle_type == "kv":
        needles = factory.generate_kv_pairs(count)
    elif needle_type == "numeric":
        needles = factory.generate_numeric_batch(count)
    else:
        needles = factory.generate_batch(count)

    if preview:
        table = Table(title=f"Generated Needles ({needle_type})")
        table.add_column("#", justify="right", width=4)
        table.add_column("Text")
        table.add_column("Expected Value", style="cyan")
        for i, n in enumerate(needles, 1):
            table.add_row(str(i), n.text, n.value)
        console.print(table)


# ──────────────────────────────────────────────────────────────
# Serve (Web UI)
# ──────────────────────────────────────────────────────────────

@app.command("serve")
def serve(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host"),
    port: int = typer.Option(8080, "--port", "-p", help="Bind port"),
    reload: bool = typer.Option(False, "--reload", help="Auto-reload on file changes (dev mode)"),
) -> None:
    """Start the HaystackBench web UI server."""
    try:
        import uvicorn
    except ImportError:
        err_console.print(
            "[red]uvicorn not installed.[/red] Run: [bold]pip install haystackbench[ui][/bold]"
        )
        raise typer.Exit(1)

    import sys
    from pathlib import Path as _Path

    # Ensure project root is on sys.path so `ui.backend.main` is importable
    # regardless of the working directory the command is invoked from.
    project_root = str(_Path(__file__).parent.parent)
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    console.print(Panel.fit(
        f"[bold green]HaystackBench Web UI[/bold green]\n"
        f"Open: [bold cyan]http://{host}:{port}[/bold cyan]",
        title="Server Starting",
    ))

    uvicorn.run(
        "ui.backend.main:app",
        host=host,
        port=port,
        reload=reload,
    )


if __name__ == "__main__":
    app()
