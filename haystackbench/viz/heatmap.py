"""2D context-length × depth heatmap visualization."""
from __future__ import annotations
import io
import logging
from typing import Any, Optional, TYPE_CHECKING

logger = logging.getLogger(__name__)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
    import numpy as np
    _MPL_AVAILABLE = True
except ImportError:
    _MPL_AVAILABLE = False


def generate_heatmap(
    results: list[dict[str, Any]],
    title: str = "NIAH Retrieval Accuracy",
    model: Optional[str] = None,
    colormap: str = "RdYlGn",
    annotate: bool = True,
    figsize: tuple[int, int] = (14, 8),
    output_path: Optional[str] = None,
) -> Optional[bytes]:
    """Generate a 2D heatmap of accuracy by context length × depth.

    Args:
        results: List of result dicts with keys: context_length, depth_percent, score.
        title: Chart title.
        model: Model name to display in subtitle.
        colormap: Matplotlib colormap name.
        annotate: If True, show score values in each cell.
        figsize: Figure size in inches.
        output_path: If set, save PNG to this path. Otherwise returns PNG bytes.

    Returns:
        PNG image as bytes if output_path is None, else None.
    """
    if not _MPL_AVAILABLE:
        raise ImportError("matplotlib not installed. Run: pip install matplotlib")

    if not results:
        raise ValueError("No results to plot")

    # Drop context-exceeded skipped cells — they'd appear as bogus 0-score entries
    results = [r for r in results if not _is_context_exceeded_error(r.get("error") or "")]
    if not results:
        raise ValueError("No valid (non-skipped) results to plot")

    # Extract unique sorted axes
    context_lengths = sorted({r["context_length"] for r in results})
    depth_percents = sorted({r["depth_percent"] for r in results})

    # Build score matrix (rows=depth, cols=context_length)
    matrix = np.full((len(depth_percents), len(context_lengths)), np.nan)
    for r in results:
        try:
            row = depth_percents.index(r["depth_percent"])
            col = context_lengths.index(r["context_length"])
            existing = matrix[row, col]
            if np.isnan(existing):
                matrix[row, col] = r["score"]
            else:
                matrix[row, col] = (existing + r["score"]) / 2  # Average multiple trials
        except (ValueError, KeyError):
            pass

    # Plotting
    fig, ax = plt.subplots(figsize=figsize)
    cmap = plt.cm.get_cmap(colormap)
    cmap.set_bad(color="#cccccc")  # Gray for missing data

    im = ax.imshow(
        matrix,
        cmap=cmap,
        vmin=0.0,
        vmax=1.0,
        aspect="auto",
        interpolation="nearest",
    )

    # Axes labels
    ax.set_xticks(range(len(context_lengths)))
    ax.set_xticklabels(
        [_format_tokens(t) for t in context_lengths],
        rotation=45,
        ha="right",
        fontsize=10,
    )
    ax.set_yticks(range(len(depth_percents)))
    ax.set_yticklabels(
        [f"{int(d * 100)}%" for d in depth_percents],
        fontsize=10,
    )

    ax.set_xlabel("Context Length (tokens)", fontsize=12, labelpad=10)
    ax.set_ylabel("Document Depth", fontsize=12, labelpad=10)

    # Title
    full_title = title
    if model:
        full_title = f"{title}\n{model}"
    ax.set_title(full_title, fontsize=14, fontweight="bold", pad=15)

    # Colorbar
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Accuracy", fontsize=11)
    cbar.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
    cbar.set_ticklabels(["0%", "25%", "50%", "75%", "100%"])

    # Annotations
    if annotate:
        for row in range(len(depth_percents)):
            for col in range(len(context_lengths)):
                val = matrix[row, col]
                if not np.isnan(val):
                    text_color = "white" if val < 0.4 or val > 0.8 else "black"
                    ax.text(
                        col, row, f"{val:.2f}",
                        ha="center", va="center",
                        fontsize=8, color=text_color, fontweight="bold",
                    )

    # Footer stats
    valid = matrix[~np.isnan(matrix)]
    if len(valid) > 0:
        overall = valid.mean()
        fig.text(
            0.5, 0.01,
            f"Overall Accuracy: {overall:.1%}  |  {len(results)} cells  |  HaystackBench",
            ha="center", fontsize=9, color="gray",
        )

    plt.tight_layout(rect=[0, 0.04, 1, 1])

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return None
    else:
        buf = io.BytesIO()
        plt.savefig(buf, format="png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        return buf.read()


def _format_tokens(n: int) -> str:
    """Format token count for axis labels."""
    if n >= 1_000_000:
        return f"{n/1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n//1000}K"
    return str(n)


def _is_context_exceeded_error(error: str) -> bool:
    """Return True if the error string indicates a context-window overflow."""
    if not error:
        return False
    e = error.lower()
    return (
        "context_length_exceeded" in e
        or "prompt is too long" in e
        or "maximum context length" in e
        or "exceeds the model's context" in e
        or "input too long" in e
    )


def heatmap_to_echarts(
    results: list[dict[str, Any]],
    model: str = "",
) -> dict[str, Any]:
    """Convert results to Apache ECharts heatmap config (for web UI).

    Args:
        results: List of result dicts.
        model: Model name for display.

    Returns:
        ECharts option dict (JSON-serializable).
    """
    if not results:
        return {}

    # Drop cells that were skipped because they exceed the model's context window.
    # These weren't actually evaluated — including them would show bogus 0-score cells.
    results = [r for r in results if not _is_context_exceeded_error(r.get("error") or "")]

    if not results:
        return {}

    context_lengths = sorted({r["context_length"] for r in results})
    depth_percents = sorted({r["depth_percent"] for r in results})

    # Build data array: [[col, row, value], ...]
    score_map: dict[tuple, float] = {}
    for r in results:
        key = (r["context_length"], r["depth_percent"])
        if key in score_map:
            score_map[key] = (score_map[key] + r["score"]) / 2
        else:
            score_map[key] = r["score"]

    data = []
    for ci, ctx in enumerate(context_lengths):
        for di, depth in enumerate(depth_percents):
            score = score_map.get((ctx, depth))
            if score is not None:
                data.append([ci, di, round(score, 4)])

    return {
        "context_lengths": context_lengths,
        "depth_percents": [round(d * 100, 1) for d in depth_percents],
        "data": data,
    }
