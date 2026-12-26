"""The two figures in docs/BENCHMARKS.md."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from bench.failover import PRIMARY, WITH, WITHOUT
from bench.saturation import EXACT, MISS, PLAIN_MISS

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, AQUA, RED = "#257de0", "#f47230", "#00b894", "#ec4647"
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
    "legend.frameon": False,
}


def draw(results: Mapping[str, Any], folder: Path) -> None:
    with plt.rc_context(STYLE):
        _saturation(results["saturation"]["steps"], folder / "saturation.png")
        _failover(results["failover"]["timelines"], folder / "failover.png")


def _saturation(steps: list[dict[str, Any]], path: Path) -> None:
    """Every step of every repeat is one point, so the spread shows."""
    figure, axis = plt.subplots(figsize=(8, 4))
    for color, name, label, spot in (
        (AQUA, MISS, "Misses", (14, 200)),
        (ORANGE, PLAIN_MISS, "Misses,\nembedding off", (98, 230)),
        (BLUE, EXACT, "Exact hits", (900, 200)),
    ):
        points = [(s["rate_per_s"], s["added_ms"]["p95"]) for s in steps if s["workload"] == name]
        rates, p95 = zip(*sorted(points), strict=True)
        axis.scatter(rates, p95, s=42, color=color, edgecolor="white", linewidth=1, zorder=3)
        axis.text(*spot, label, color=INK, ha="left", va="bottom")
    axis.set(
        xscale="log",
        yscale="log",
        title="Latency added by one gateway process, by request rate",
        xlabel="Requests per second (log scale)",
        ylabel="Added latency at p95, ms (log scale)",
    )
    axis.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    axis.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    axis.set_xticks([20, 50, 100, 200, 500, 1000, 2000, 4000])
    axis.minorticks_off()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _failover(timelines: Mapping[str, Any], path: Path) -> None:
    """Every request of one repeat, at the moment it was due."""
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.9), sharex=True, sharey=True)
    for axis, arm in zip(axes, (WITHOUT, WITH), strict=True):
        line = timelines[f"hangs, {arm}"]
        points = list(
            zip(line["due_s"], line["latency_ms"], line["ok"], line["model"], strict=True)
        )
        for color, marker, label, keep in (
            (BLUE, "o", "Answered by the preferred model", lambda ok, m: ok and m == PRIMARY),
            (AQUA, "s", "Answered by the fallback", lambda ok, m: ok and m != PRIMARY),
            (RED, "x", "Failed", lambda ok, m: not ok),
        ):
            chosen = [(due, ms / 1000) for due, ms, ok, model in points if keep(ok, model)]
            due, seconds = zip(*chosen, strict=True) if chosen else ((), ())
            axis.scatter(due, seconds, s=16, color=color, marker=marker, label=label)
        axis.axvspan(0, line["fault_s"], color=GRID, alpha=0.5, lw=0, zorder=0)
        axis.text(0.1, 3.75, "Preferred model hangs", color=MUTED, va="center")
        axis.set(
            title=f"{arm.capitalize()} the resilience layer",
            xlabel="Request sent, seconds after the hang began",
            ylim=(0, 4),
        )
    axes[0].set_ylabel("Response time, s")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncols=3)
    figure.tight_layout(rect=(0, 0.08, 1, 1))
    figure.savefig(path, dpi=150)
    plt.close(figure)
