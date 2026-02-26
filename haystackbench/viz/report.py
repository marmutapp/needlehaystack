"""Self-contained HTML report generator."""
from __future__ import annotations
import base64
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from haystackbench.viz.heatmap import generate_heatmap, heatmap_to_echarts


def generate_html_report(
    experiment: dict[str, Any],
    results: list[dict[str, Any]],
    output_path: Path,
) -> None:
    """Generate a self-contained HTML report for an experiment.

    The report includes:
    - Experiment metadata
    - Heatmap charts (one per model, embedded as base64 PNG)
    - Summary statistics table
    - Full results table (sortable)
    - Export buttons

    Args:
        experiment: Experiment record dict (from ResultStore).
        results: List of result dicts.
        output_path: Where to write the .html file.
    """
    models = sorted({r["model"] for r in results})
    charts_html = ""

    for model in models:
        model_results = [r for r in results if r["model"] == model]
        try:
            png_bytes = generate_heatmap(model_results, model=model)
            if png_bytes:
                b64 = base64.b64encode(png_bytes).decode()
                charts_html += f"""
                <div class="chart-container">
                    <h3>{model}</h3>
                    <img src="data:image/png;base64,{b64}" alt="Heatmap for {model}" style="max-width:100%;">
                </div>
                """
        except Exception as e:
            charts_html += f'<p class="error">Chart error for {model}: {e}</p>'

    # Summary stats
    summary_rows = ""
    for model in models:
        model_results = [r for r in results if r["model"] == model]
        if not model_results:
            continue
        scores = [r["score"] for r in model_results]
        correct = sum(1 for r in model_results if r.get("is_correct"))
        avg_latency = sum(r.get("latency_ms", 0) for r in model_results) / len(model_results)
        summary_rows += f"""
        <tr>
            <td>{model}</td>
            <td>{sum(scores)/len(scores):.1%}</td>
            <td>{correct}/{len(model_results)}</td>
            <td>{avg_latency:.0f}ms</td>
        </tr>
        """

    # Results table rows (first 500)
    table_rows = ""
    for r in results[:500]:
        score_color = "#2dc653" if r.get("is_correct") else "#e63946"
        table_rows += f"""
        <tr>
            <td>{r.get("model","")}</td>
            <td>{r.get("context_length","")}</td>
            <td>{int(r.get("depth_percent",0)*100)}%</td>
            <td style="color:{score_color};font-weight:bold">{r.get("score",0):.2f}</td>
            <td>{r.get("latency_ms",0)}ms</td>
        </tr>
        """

    config_json = experiment.get("config_json", "{}")
    try:
        config_pretty = json.dumps(json.loads(config_json), indent=2)
    except Exception:
        config_pretty = config_json

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>HaystackBench Report — {experiment.get("name","")}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
         background: #f0f2f5; color: #1a1f36; margin: 0; padding: 20px; }}
  .container {{ max-width: 1200px; margin: 0 auto; }}
  h1 {{ color: #1a1f36; border-bottom: 3px solid #4361ee; padding-bottom: 10px; }}
  h2 {{ color: #4361ee; margin-top: 30px; }}
  h3 {{ color: #252b48; }}
  .meta {{ background: white; border-radius: 8px; padding: 16px; margin: 16px 0;
           box-shadow: 0 2px 8px rgba(0,0,0,0.08); }}
  .meta p {{ margin: 6px 0; color: #555; }}
  .chart-container {{ background: white; border-radius: 8px; padding: 20px;
                       margin: 16px 0; box-shadow: 0 2px 8px rgba(0,0,0,0.08); text-align: center; }}
  table {{ width: 100%; border-collapse: collapse; background: white;
           border-radius: 8px; overflow: hidden; box-shadow: 0 2px 8px rgba(0,0,0,0.08); }}
  th {{ background: #1a1f36; color: white; padding: 12px 16px; text-align: left; }}
  td {{ padding: 10px 16px; border-bottom: 1px solid #eee; }}
  tr:last-child td {{ border-bottom: none; }}
  tr:hover td {{ background: #f8f9ff; }}
  .badge {{ display: inline-block; padding: 3px 10px; border-radius: 12px;
            font-size: 12px; font-weight: bold; }}
  .badge-complete {{ background: #d4edda; color: #155724; }}
  .footer {{ text-align: center; color: #999; margin-top: 40px; font-size: 13px; }}
  pre {{ background: #f4f4f4; padding: 12px; border-radius: 6px; overflow-x: auto;
         font-size: 12px; max-height: 300px; overflow-y: auto; }}
</style>
</head>
<body>
<div class="container">
  <h1>HaystackBench Report</h1>

  <div class="meta">
    <p><strong>Experiment:</strong> {experiment.get("name","")}</p>
    <p><strong>Status:</strong> <span class="badge badge-complete">{experiment.get("status","")}</span></p>
    <p><strong>Created:</strong> {experiment.get("created_at","")}</p>
    <p><strong>Total Cells:</strong> {experiment.get("total_cells",0)}</p>
    <p><strong>Completed:</strong> {experiment.get("completed_cells",0)}</p>
  </div>

  <h2>Heatmaps</h2>
  {charts_html if charts_html else '<p>No charts available.</p>'}

  <h2>Summary by Model</h2>
  <table>
    <thead><tr><th>Model</th><th>Avg Accuracy</th><th>Correct Cells</th><th>Avg Latency</th></tr></thead>
    <tbody>{summary_rows}</tbody>
  </table>

  <h2>Results (first 500 cells)</h2>
  <table>
    <thead><tr><th>Model</th><th>Context Length</th><th>Depth</th><th>Score</th><th>Latency</th></tr></thead>
    <tbody>{table_rows}</tbody>
  </table>

  <h2>Configuration</h2>
  <pre>{config_pretty}</pre>

  <div class="footer">
    Generated by <strong>HaystackBench</strong> on {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
  </div>
</div>
</body>
</html>"""

    output_path.write_text(html, encoding="utf-8")


def export_csv(results: list[dict[str, Any]]) -> str:
    """Export results as CSV string."""
    if not results:
        return ""
    import csv
    import io
    buf = io.StringIO()
    fieldnames = [
        "experiment_id", "model", "provider", "context_length", "depth_percent",
        "num_needles", "trial_number", "score", "is_correct",
        "prompt_tokens", "completion_tokens", "latency_ms", "error",
    ]
    writer = csv.DictWriter(buf, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(results)
    return buf.getvalue()
