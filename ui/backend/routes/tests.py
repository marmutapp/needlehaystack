"""Routes for experiment management and execution."""
from __future__ import annotations
import asyncio
import uuid
from typing import Any, Optional

from fastapi import APIRouter, BackgroundTasks, HTTPException, Query, Request
from pydantic import BaseModel

router = APIRouter()


# ── Request models ────────────────────────────────────────────────────────────

class ExperimentCreateRequest(BaseModel):
    """Wizard-style experiment creation payload sent by the UI."""
    models: list[str]                    # ["provider/model_id", ...]
    preset: str = "standard"
    task_type: str = "s_rt"
    haystack_source: str = "paul_graham"
    dry_run: bool = False
    context_lengths: Optional[list[int]] = None
    depth_percents: Optional[list[float]] = None
    num_needles: Optional[list[int]] = None          # e.g. [2, 3, 5] for M-RT/M-RS
    depth_distribution: Optional[str] = None         # uniform|centered|random|bookends
    custom_needle_ids: Optional[list[int]] = None    # IDs from the settings needle library


# ── Helpers ───────────────────────────────────────────────────────────────────

def _result_to_cell_msg(r: Any) -> dict:
    """Convert a ResultRecord to the WebSocket cell_result data dict."""
    return {
        "context_length": r.context_length,
        "depth_percent": round(r.depth_percent * 100, 1),  # 0-1 → 0-100
        "score": r.score,
        "pass": r.is_correct,
        "latency_ms": r.latency_ms,
        "model": r.model,
        "error": r.error,
    }


async def _build_config_from_request(
    body: ExperimentCreateRequest, request: Optional[Any] = None
) -> Any:
    """Convert wizard request into a full ExperimentConfig."""
    from haystackbench.config.presets import get_preset
    from haystackbench.config.schema import ModelConfig

    config = get_preset(body.preset)

    # Override task type and haystack source (both are str enums — assign directly)
    config.task_type = body.task_type
    config.haystack_config.source = body.haystack_source

    # Parse "provider/model_id" strings into ModelConfig objects
    model_configs = []
    for m in body.models:
        if "/" not in m:
            raise ValueError(f"Invalid model format '{m}' — expected 'provider/model_id'")
        provider, model_id = m.split("/", 1)
        model_configs.append(ModelConfig(provider=provider, model=model_id))
    config.models = model_configs

    if body.context_lengths:
        config.context_lengths = body.context_lengths
    if body.depth_percents:
        # Accept both 0–100 and 0.0–1.0 ranges
        config.depth_percents = [d / 100 if d > 1.0 else d for d in body.depth_percents]

    # Multi-needle count: use explicit value if provided, otherwise apply a
    # sensible default so m_rt/m_rs/counting tasks don't silently run as 1 needle.
    _MULTI_NEEDLE_TASKS = {"m_rt", "m_rs", "counting", "conflicting"}
    if body.num_needles:
        config.num_needles = [n for n in body.num_needles if n >= 1]
    elif body.task_type in _MULTI_NEEDLE_TASKS:
        config.num_needles = [3]  # Default: 3 needles for multi-needle tasks

    # Depth distribution for multi-needle placement
    _VALID_DISTRIBUTIONS = {"uniform", "centered", "random", "bookends"}
    if body.depth_distribution and body.depth_distribution in _VALID_DISTRIBUTIONS:
        config.depth_distribution = body.depth_distribution

    # Custom needles: load from DB and embed directly in the config so the
    # experiment is fully self-contained even if the library entry is later deleted.
    if body.custom_needle_ids and request is not None:
        from haystackbench.config.schema import CustomNeedleSpec
        needle_store = request.app.state.custom_needle_store
        rows = await needle_store.get_needles_by_ids(body.custom_needle_ids)
        config.custom_needles = [
            CustomNeedleSpec(
                needle_text=r["needle_text"],
                expected_answer=r["expected_answer"],
                question=r.get("question", ""),
                name=r.get("name", ""),
            )
            for r in rows
        ]

    # Regenerate the name to reflect the actual (post-override) configuration.
    # The preset name describes the preset template, not the experiment as run.
    config.name = _generate_experiment_name(config)

    return config


def _generate_experiment_name(config: Any) -> str:
    """Build a descriptive name from the actual experiment configuration."""

    def _fmt_ctx(n: int) -> str:
        if n >= 1_000_000:
            v = n / 1_000_000
            return f"{v:.0f}M" if v == int(v) else f"{v:.1f}M"
        if n >= 1000:
            v = n / 1000
            return f"{v:.0f}K" if v == int(v) else f"{v:.1f}K"
        return str(n)

    task = str(config.task_type).upper().replace("_", "-")

    # Context range
    ctxs = sorted(config.context_lengths)
    if len(ctxs) == 1:
        ctx_label = _fmt_ctx(ctxs[0])
    else:
        ctx_label = f"{_fmt_ctx(ctxs[0])}–{_fmt_ctx(ctxs[-1])}"

    # Multi-needle info
    _MULTI_NEEDLE_TASKS = {"m_rt", "m_rs", "counting", "conflicting"}
    dist = str(config.depth_distribution)
    is_multi = str(config.task_type) in _MULTI_NEEDLE_TASKS
    _DEPTH_INDEPENDENT = {"uniform", "bookends"}

    if is_multi:
        needle_counts = config.num_needles
        n_str = "+".join(str(n) for n in needle_counts)
        needle_label = f"{n_str} needle{'s' if sum(needle_counts) != 1 else ''} ({dist})"
        # Depth axis is collapsed to 1 for depth-independent distributions
        if dist in _DEPTH_INDEPENDENT:
            depth_label = "uniform spread"
        else:
            depth_label = f"{len(config.depth_percents)} depths"
    else:
        needle_label = None
        depth_label = f"{len(config.depth_percents)} depths"

    trials = config.trials_per_cell
    trial_label = f"{trials} trial{'s' if trials > 1 else ''}"

    parts = [task]
    if needle_label:
        parts.append(needle_label)
    parts.append(f"{len(ctxs)} ctx ({ctx_label})")
    parts.append(depth_label)
    parts.append(trial_label)

    return " · ".join(parts)


# ── Routes ────────────────────────────────────────────────────────────────────

@router.get("")
async def list_experiments(request: Request) -> list[dict]:
    """List all experiments."""
    store = request.app.state.result_store
    return await store.list_experiments()


@router.get("/cost-estimate")
async def cost_estimate_query(
    request: Request,
    preset: str = Query("standard"),
    task_type: str = Query("s_rt"),
    haystack_source: str = Query("paul_graham"),
    models: str = Query(""),  # comma-separated "provider/model_id"
) -> dict:
    """Estimate cost from query parameters (no saved experiment needed)."""
    from haystackbench.core.runner import TestRunner

    model_list = [m.strip() for m in models.split(",") if m.strip()]
    body = ExperimentCreateRequest(
        models=model_list,
        preset=preset,
        task_type=task_type,
        haystack_source=haystack_source,
        dry_run=True,
    )
    try:
        config = await _build_config_from_request(body, request)
    except (ValueError, KeyError) as e:
        raise HTTPException(status_code=422, detail=str(e))

    extra_ctx = await request.app.state.custom_model_store.context_window_map()
    runner = TestRunner()
    estimate = await runner.estimate_cost(config, extra_context_windows=extra_ctx)
    return {
        "total_cells": estimate.total_cells,
        "estimated_tokens": estimate.estimated_prompt_tokens + estimate.estimated_completion_tokens,
        "estimated_cost_usd": estimate.estimated_cost_usd,
        "breakdown_by_model": estimate.breakdown_by_model,
        "skipped_by_model": estimate.skipped_by_model,
    }


@router.post("")
async def create_experiment(
    request: Request,
    body: ExperimentCreateRequest,
    background_tasks: BackgroundTasks,
) -> dict:
    """Create (and optionally dry-run) an experiment from the wizard payload."""
    from haystackbench.core.runner import TestRunner

    try:
        config = await _build_config_from_request(body, request)
    except (ValueError, KeyError) as e:
        raise HTTPException(status_code=422, detail=str(e))

    # ── Dry-run: return cost estimate without saving ──────────────────────────
    if body.dry_run:
        extra_ctx = await request.app.state.custom_model_store.context_window_map()
        runner = TestRunner()
        estimate = await runner.estimate_cost(config, extra_context_windows=extra_ctx)
        return {
            "dry_run": True,
            "total_cells": estimate.total_cells,
            "estimated_tokens": (
                estimate.estimated_prompt_tokens + estimate.estimated_completion_tokens
            ),
            "estimated_cost_usd": estimate.estimated_cost_usd,
            "skipped_by_model": estimate.skipped_by_model,
        }

    # ── Real run: save experiment then start it in the background ─────────────
    exp_id = str(uuid.uuid4())
    store = request.app.state.result_store
    await store.save_experiment(exp_id, config)

    # Auto-start the run so the progress page immediately sees activity
    from haystackbench.core.runner import ProgressEvent
    from haystackbench.providers import build_providers_from_config
    from ui.backend.websocket import manager

    credential_store = request.app.state.credential_store
    providers = build_providers_from_config(config.models, credential_store)
    runner = TestRunner(storage=store)
    active = request.app.state.active_experiments
    active[exp_id] = runner

    async def run_bg() -> None:
        def on_progress(event: ProgressEvent) -> None:
            if event.current_result:
                asyncio.create_task(manager.broadcast(exp_id, {
                    "type": "cell_result",
                    "data": _result_to_cell_msg(event.current_result),
                }))

        try:
            result = await runner.run_experiment(
                config=config,
                providers=providers,
                progress_callback=on_progress,
                experiment_id=exp_id,
            )
            await store.update_experiment_summary(
                exp_id,
                accuracy=result.overall_accuracy,
                cells_correct=result.cells_correct,
                elapsed_seconds=result.total_elapsed_seconds,
                cost_usd=result.total_cost_usd,
                total_cells=result.total_cells,
            )
            await manager.broadcast(exp_id, {
                "type": "experiment_complete",
                "data": {
                    "experiment": {
                        "overall_accuracy": result.overall_accuracy,
                        "total_cells": result.total_cells,
                        "cells_correct": result.cells_correct,
                        "elapsed_seconds": result.total_elapsed_seconds,
                    },
                    "cells": [_result_to_cell_msg(r) for r in result.results],
                },
            })
        except Exception as e:
            await manager.broadcast(exp_id, {"type": "error", "data": {"message": str(e)}})
        finally:
            active.pop(exp_id, None)

    background_tasks.add_task(run_bg)

    return {"id": exp_id, "name": config.name, "total_cells": config.total_cells}


@router.get("/{experiment_id}")
async def get_experiment(experiment_id: str, request: Request) -> dict:
    """Get experiment details, with config fields denormalised for the UI."""
    import json as _json
    store = request.app.state.result_store
    exp = await store.load_experiment(experiment_id)
    if not exp:
        raise HTTPException(status_code=404, detail="Experiment not found")

    # Denormalise frequently-accessed config fields so the UI doesn't have to
    # parse the raw config_json string itself.
    if exp.get("config_json"):
        try:
            cfg = _json.loads(exp["config_json"])
            exp["task_type"] = cfg.get("task_type")
            exp["haystack_source"] = (cfg.get("haystack_config") or {}).get("source")
            exp["models"] = [
                f"{m['provider']}/{m['model']}"
                for m in (cfg.get("models") or [])
            ]
        except Exception:
            pass  # Leave fields absent rather than crashing

    return exp


@router.get("/{experiment_id}/cost-estimate")
async def cost_estimate_by_id(experiment_id: str, request: Request) -> dict:
    """Estimate cost for an already-saved experiment."""
    import json
    from haystackbench.config.schema import ExperimentConfig
    from haystackbench.core.runner import TestRunner

    store = request.app.state.result_store
    exp = await store.load_experiment(experiment_id)
    if not exp:
        raise HTTPException(status_code=404, detail="Experiment not found")

    config = ExperimentConfig(**json.loads(exp["config_json"]))
    runner = TestRunner()
    estimate = await runner.estimate_cost(config)
    return {
        "total_cells": estimate.total_cells,
        "estimated_prompt_tokens": estimate.estimated_prompt_tokens,
        "estimated_completion_tokens": estimate.estimated_completion_tokens,
        "estimated_cost_usd": estimate.estimated_cost_usd,
        "breakdown_by_model": estimate.breakdown_by_model,
    }


@router.post("/{experiment_id}/run")
async def start_experiment(
    experiment_id: str,
    request: Request,
    background_tasks: BackgroundTasks,
) -> dict:
    """Start running a saved experiment in the background."""
    import json
    from haystackbench.config.schema import ExperimentConfig
    from haystackbench.core.runner import TestRunner, ProgressEvent
    from haystackbench.providers import build_providers_from_config
    from ui.backend.websocket import manager

    store = request.app.state.result_store
    credential_store = request.app.state.credential_store

    exp = await store.load_experiment(experiment_id)
    if not exp:
        raise HTTPException(status_code=404, detail="Experiment not found")

    config_data = json.loads(exp["config_json"])
    config = ExperimentConfig(**config_data)
    providers = build_providers_from_config(config.models, credential_store)

    runner = TestRunner(storage=store)
    active = request.app.state.active_experiments
    active[experiment_id] = runner

    async def run_bg() -> None:
        def on_progress(event: ProgressEvent) -> None:
            if event.current_result:
                asyncio.create_task(manager.broadcast(experiment_id, {
                    "type": "cell_result",
                    "data": _result_to_cell_msg(event.current_result),
                }))

        try:
            result = await runner.run_experiment(
                config=config,
                providers=providers,
                progress_callback=on_progress,
                experiment_id=experiment_id,
            )
            await store.update_experiment_summary(
                experiment_id,
                accuracy=result.overall_accuracy,
                cells_correct=result.cells_correct,
                elapsed_seconds=result.total_elapsed_seconds,
                cost_usd=result.total_cost_usd,
                total_cells=result.total_cells,
            )
            await manager.broadcast(experiment_id, {
                "type": "experiment_complete",
                "data": {
                    "experiment": {
                        "overall_accuracy": result.overall_accuracy,
                        "total_cells": result.total_cells,
                        "cells_correct": result.cells_correct,
                        "elapsed_seconds": result.total_elapsed_seconds,
                    },
                    "cells": [_result_to_cell_msg(r) for r in result.results],
                },
            })
        except Exception as e:
            await manager.broadcast(experiment_id, {"type": "error", "data": {"message": str(e)}})
        finally:
            active.pop(experiment_id, None)

    background_tasks.add_task(run_bg)
    return {"status": "started", "experiment_id": experiment_id}


@router.post("/{experiment_id}/stop")
async def stop_experiment(experiment_id: str, request: Request) -> dict:
    """Stop a running experiment."""
    active = request.app.state.active_experiments
    runner = active.get(experiment_id)
    if runner:
        runner.stop()
        return {"status": "stopping", "experiment_id": experiment_id}
    return {"status": "not_running", "experiment_id": experiment_id}
