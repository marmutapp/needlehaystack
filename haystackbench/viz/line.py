"""Line charts for accuracy vs context length / depth."""
from __future__ import annotations
import io
from typing import Any, Optional

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    _MPL_AVAILABLE = True
except ImportError:
    _MPL_AVAILABLE = False


def generate_accuracy_vs_context(
    results_by_model: dict[str, list[dict[str, Any]]],
    title: str = "Accuracy vs. Context Length",
    figsize: tuple[int, int] = (12, 6),
    output_path: Optional[str] = None,
) -> Optional[bytes]:
    """Line chart: accuracy vs context length, one line per model.

    Args:
        results_by_model: {model_name: [result_dicts]}.
        title: Chart title.
        figsize: Figure size.
        output_path: Save path or None for bytes.

    Returns:
        PNG bytes or None.
    """
    if not _MPL_AVAILABLE:
        raise ImportError("matplotlib not installed.")

    fig, ax = plt.subplots(figsize=figsize)
    colors = ["#4361ee", "#2dc653", "#e63946", "#f4a261", "#9b5de5"]

    for idx, (model, results) in enumerate(results_by_model.items()):
        context_lengths = sorted({r["context_length"] for r in results})
        means = []
        for ctx in context_lengths:
            cell_scores = [r["score"] for r in results if r["context_length"] == ctx]
            means.append(sum(cell_scores) / len(cell_scores) if cell_scores else 0.0)

        color = colors[idx % len(colors)]
        ax.plot(
            range(len(context_lengths)), means,
            "o-", label=model, color=color, linewidth=2, markersize=6,
        )

    from haystackbench.viz.heatmap import _format_tokens
    all_lengths = sorted({r["context_length"] for results in results_by_model.values() for r in results})
    ax.set_xticks(range(len(all_lengths)))
    ax.set_xticklabels([_format_tokens(t) for t in all_lengths], rotation=45, ha="right")
    ax.set_xlabel("Context Length (tokens)", fontsize=12)
    ax.set_ylabel("Mean Accuracy", fontsize=12)
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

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
