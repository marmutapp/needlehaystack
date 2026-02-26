"""Radar/spider chart for multi-task performance visualization."""
from __future__ import annotations
import io
import math
from typing import Any, Optional

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    _MPL_AVAILABLE = True
except ImportError:
    _MPL_AVAILABLE = False


def generate_radar(
    task_scores: dict[str, dict[str, float]],
    title: str = "Multi-Task Performance",
    figsize: tuple[int, int] = (10, 8),
    output_path: Optional[str] = None,
) -> Optional[bytes]:
    """Generate a radar chart comparing models across task types.

    Args:
        task_scores: {model_name: {task_name: score}}.
        title: Chart title.
        figsize: Figure size in inches.
        output_path: If set, save PNG to this path.

    Returns:
        PNG bytes if output_path is None, else None.
    """
    if not _MPL_AVAILABLE:
        raise ImportError("matplotlib not installed.")

    if not task_scores:
        raise ValueError("No data to plot")

    tasks = sorted({t for scores in task_scores.values() for t in scores})
    n = len(tasks)
    if n < 3:
        raise ValueError("Need at least 3 task types for a radar chart")

    angles = [2 * math.pi * i / n for i in range(n)]
    angles += angles[:1]  # Close the polygon

    fig, ax = plt.subplots(figsize=figsize, subplot_kw={"projection": "polar"})
    colors = ["#4361ee", "#2dc653", "#e63946", "#f4a261", "#9b5de5", "#00b4d8"]

    for idx, (model, scores) in enumerate(task_scores.items()):
        values = [scores.get(t, 0.0) for t in tasks]
        values += values[:1]
        color = colors[idx % len(colors)]
        ax.plot(angles, values, "o-", linewidth=2, label=model, color=color)
        ax.fill(angles, values, alpha=0.1, color=color)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([t.upper().replace("_", "\n") for t in tasks], fontsize=10)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["25%", "50%", "75%", "100%"], fontsize=8)
    ax.set_title(title, fontsize=14, fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), fontsize=10)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return None
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.read()
