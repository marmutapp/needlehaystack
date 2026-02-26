"""Routes for experiment management and execution."""
from __future__ import annotations
import asyncio
import uuid
from typing import Any

from fastapi import APIRouter, BackgroundTasks, HTTPException, Request

router = APIRouter()


@router.get("")
async def list_experiments(request: Request) -> list[dict]:
    """List all experiments."""
    store = request.app.state.result_store
    return await store.list_experiments()


@router.post("")
async def create_experiment(request: Request, body: dict) -> dict:
    """Create and persist a new experiment config."""
    from haystackbench.config.schema import ExperimentConfig
    try:
        config = ExperimentConfig(**body)
    except Exception as e:
        raise HTTPException(status_code=422, detail=str(e))
    exp_id = str(uuid.uuid4())
    store = request.app.state.result_store
    await store.save_experiment(exp_id, config)
    return {"experiment_id": exp_id, "name": config.name, "total_cells": config.total_cells}


@router.get("/{experiment_id}")
async def get_experiment(experiment_id: str, request: Request) -> dict:
    """Get experiment details."""
    store = request.app.state.result_store
    exp = await store.load_experiment(experiment_id)
    if not exp:
        raise HTTPException(status_code=404, detail="Experiment not found")
    return exp


@router.post("/{experiment_id}/run")
async def start_experiment(
    experiment_id: str,
    request: Request,
    background_tasks: BackgroundTasks,
) -> dict:
    """Start running an experiment in the background."""
    import json
    from haystackbench.config.schema import ExperimentConfig
    from haystackbench.core.runner import TestRunner, ProgressEvent
    from haystackbench.providers import build_providers_from_config
    from ui.backend.websocket import manager

    store = request.app.state.result_store
    cache = request.app.state.response_cache
    credential_store = request.app.state.credential_store

    exp = await store.load_experiment(experiment_id)
    if not exp:
        raise HTTPException(status_code=404, detail="Experiment not found")

    config_data = json.loads(exp["config_json"])
    config = ExperimentConfig(**config_data)
    providers = build_providers_from_config(config.models, credential_store)

    runner = TestRunner(storage=store, cache=cache)
    active = request.app.state.active_experiments
    active[experiment_id] = runner

    async def run_bg() -> None:
        def on_progress(event: ProgressEvent) -> None:
            asyncio.create_task(manager.broadcast(experiment_id, {
                "type": "progress",
                "completed_cells": event.completed_cells,
                "total_cells": event.total_cells,
                "elapsed_seconds": event.elapsed_seconds,
                "estimated_remaining_seconds": event.estimated_remaining_seconds,
                "current_result": {
                    "model": event.current_result.model if event.current_result else None,
                    "context_length": event.current_result.context_length if event.current_result else None,
                    "depth_percent": event.current_result.depth_percent if event.current_result else None,
                    "score": event.current_result.score if event.current_result else None,
                    "is_correct": event.current_result.is_correct if event.current_result else None,
                } if event.current_result else None,
            }))

        try:
            result = await runner.run_experiment(
                config=config,
                providers=providers,
                progress_callback=on_progress,
                experiment_id=experiment_id,
            )
            await manager.broadcast(experiment_id, {
                "type": "complete",
                "overall_accuracy": result.overall_accuracy,
                "total_cells": result.total_cells,
                "cells_correct": result.cells_correct,
                "elapsed_seconds": result.total_elapsed_seconds,
            })
        except Exception as e:
            await manager.broadcast(experiment_id, {"type": "error", "message": str(e)})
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


@router.get("/{experiment_id}/cost-estimate")
async def cost_estimate(experiment_id: str, request: Request) -> dict:
    """Estimate cost before running."""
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
