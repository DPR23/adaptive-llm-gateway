"""The two figures in docs/CACHE_EVAL.md."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from llmgate.ml.cache_eval.data import FloatArray

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
COLORS = ("#257de0", "#f47230", "#00b894")
STYLE: dict[Any, Any] = {
    "font.size": 10,
    "text.color": INK,
    "axes.labelcolor": MUTED,
    "axes.edgecolor": GRID,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "axes.titlelocation": "left",
    "axes.titlesize": 11,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "lines.linewidth": 2,
    "lines.solid_capstyle": "round",
    "legend.frameon": False,
}


def served_by_threshold(
    path: Path, grid: FloatArray, panels: Mapping[str, Mapping[str, FloatArray]], threshold: float
) -> None:
    """One panel per system: share of each kind of pair that the cache would serve."""
    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(1, len(panels), figsize=(9, 3.9), sharey=True)
        for axis, (title, series) in zip(axes, panels.items(), strict=True):
            for color, (name, share) in zip(COLORS, series.items(), strict=True):
                axis.plot(grid, share, color=color, label=name)
            _mark_threshold(axis, threshold)
            axis.set(title=title, xlabel="Similarity threshold", ylim=(0, 1.02))
            axis.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
        axes[0].set_ylabel("Share of pairs served")
        handles, labels = axes[0].get_legend_handles_labels()
        figure.legend(handles, labels, loc="lower center", ncols=len(labels))
        figure.tight_layout(rect=(0, 0.08, 1, 1))
        _save(figure, path)


def trade_off(
    path: Path, curves: Sequence[tuple[str, FloatArray, FloatArray]], marks: Mapping[str, Any]
) -> None:
    """False-hit rate against recall; ``marks`` labels chosen (recall, false-hit rate) points."""
    with plt.rc_context(STYLE):
        figure, axis = plt.subplots(figsize=(6.4, 4))
        for color, (name, recall, wrong) in zip(COLORS, curves, strict=False):
            axis.plot(recall, wrong, color=color, label=name)
        for label, (x, y) in marks.items():
            axis.plot(x, y, "o", color=COLORS[0], markersize=8, mec="white", mew=2, zorder=3)
            axis.annotate(label, (x, y), xytext=(7, -11), textcoords="offset points", fontsize=9)
        axis.set(
            xlabel="Recall: share of true duplicates served",
            ylabel="False-hit rate: share of hits that are wrong",
            xlim=(0, 1),
            ylim=(-0.02, 0.52),
        )
        for side in (axis.xaxis, axis.yaxis):
            side.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
        axis.legend(loc="upper left")
        figure.tight_layout()
        _save(figure, path)


def _mark_threshold(axis: Any, threshold: float) -> None:
    axis.axvline(threshold, color=MUTED, linewidth=1.5, linestyle=(0, (4, 3)), zorder=1)
    axis.annotate(
        f"{threshold:.2f}",
        (threshold, 1.02),
        xytext=(0, 3),
        textcoords="offset points",
        ha="center",
        fontsize=9,
        color=MUTED,
    )


def _save(figure: Any, path: Path) -> None:
    figure.savefig(path, dpi=160, metadata={"Software": None})
    plt.close(figure)
