"""Routes for results retrieval and export."""
from __future__ import annotations
from fastapi import APIRouter, HTTPException, Request, Query
from fastapi.responses import PlainTextResponse, HTMLResponse

router = APIRouter()


@router.get("/{experiment_id}")
async def get_results(experiment_id: str, request: Request) -> list[dict]:
    """Get all results for an experiment."""
    store = request.app.state.result_store
    results = await store.load_results(experiment_id)
    if not results:
        raise HTTPException(status_code=404, detail="No results found")
    return results


@router.get("/{experiment_id}/summary")
async def get_summary(experiment_id: str, request: Request) -> dict:
    """Get summary statistics for an experiment."""
    store = request.app.state.result_store
    results = await store.load_results(experiment_id)
    if not results:
        raise HTTPException(status_code=404, detail="No results found")

    models = sorted({r["model"] for r in results})
    by_model = {}
    for m in models:
        mr = [r for r in results if r["model"] == m]
        scores = [r["score"] for r in mr]
        by_model[m] = {
            "mean_accuracy": sum(scores) / len(scores),
            "cells_correct": sum(1 for r in mr if r.get("is_correct")),
            "total_cells": len(mr),
            "avg_latency_ms": sum(r.get("latency_ms", 0) for r in mr) / len(mr),
        }
    return {"models": by_model, "total_results": len(results)}


@router.get("/{experiment_id}/export")
async def export_results(
    experiment_id: str,
    request: Request,
    format: str = Query("json", description="json, csv, or html"),
) -> object:
    """Export experiment results in the specified format."""
    from haystackbench.viz.report import generate_html_report, export_csv
    import json

    store = request.app.state.result_store
    exp = await store.load_experiment(experiment_id)
    results = await store.load_results(experiment_id)

    if not exp:
        raise HTTPException(status_code=404, detail="Experiment not found")

    if format == "json":
        return results
    elif format == "csv":
        csv_content = export_csv(results)
        return PlainTextResponse(csv_content, media_type="text/csv")
    elif format == "html":
        from pathlib import Path
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".html", delete=False) as f:
            tmp = Path(f.name)
        generate_html_report(exp, results, tmp)
        html_content = tmp.read_text()
        tmp.unlink()
        return HTMLResponse(html_content)
    else:
        raise HTTPException(status_code=400, detail=f"Unknown format: {format}")


@router.get("/{experiment_id}/heatmap-data")
async def get_heatmap_data(
    experiment_id: str,
    request: Request,
    model: str = Query(None, description="Filter by model"),
) -> dict:
    """Get ECharts-formatted heatmap data."""
    from haystackbench.viz.heatmap import heatmap_to_echarts

    store = request.app.state.result_store
    results = await store.load_results(experiment_id)
    if model:
        results = [r for r in results if r["model"] == model]
    if not results:
        raise HTTPException(status_code=404, detail="No results found")

    return heatmap_to_echarts(results, model=model or "")
