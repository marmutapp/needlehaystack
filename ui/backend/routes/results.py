"""Routes for results retrieval and export."""
from __future__ import annotations
import json
from fastapi import APIRouter, HTTPException, Request, Query
from fastapi.responses import PlainTextResponse, HTMLResponse

router = APIRouter()


@router.delete("/cache")
async def clear_response_cache(request: Request) -> dict:
    """Clear all cached LLM responses.

    Useful when stale cached responses (e.g. empty content from a broken run)
    are causing cells to silently fail. Safe to call at any time — only affects
    the response cache, not experiment records or results.
    """
    cache = request.app.state.response_cache
    count = await cache.clear()
    return {"cleared": count, "message": f"Cleared {count} cached response(s)"}


@router.get("/{experiment_id}/cells")
async def get_cells(experiment_id: str, request: Request) -> list[dict]:
    """Get per-cell results with denormalised fields for the UI table."""
    store = request.app.state.result_store
    rows = await store.load_results(experiment_id)
    if not rows:
        raise HTTPException(status_code=404, detail="No results found")
    cells = []
    for r in rows:
        meta = json.loads(r.get("metadata_json") or "{}")
        needle_texts = meta.get("needle_texts") or []
        cells.append({
            "context_length": r["context_length"],
            "depth_percent": round(r["depth_percent"] * 100, 1),
            # needles: full list for multi-needle tasks; needle: first item for
            # backward-compatible table preview
            "needles": needle_texts,
            "needle": needle_texts[0] if needle_texts else "",
            "expected": meta.get("expected_answer", ""),
            "question": meta.get("question", ""),
            "haystack_text": meta.get("haystack_text", ""),
            "response": r.get("response_text", ""),
            "score": r.get("score"),
            "pass": bool(r.get("is_correct")),
            "latency_ms": r.get("latency_ms"),
            "model": r.get("model"),
            "error": r.get("error"),
            "evaluation_explanation": meta.get("evaluation_explanation", ""),
            "actual_depths": meta.get("actual_depths", []),
        })
    return cells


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
