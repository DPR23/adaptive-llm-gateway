"""The three figures in docs/ROUTER_EVAL.md."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator, PercentFormatter

from llmgate.ml.router.evaluate import Floats

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
ROUTER, ORACLE, RANDOM = "#257de0", "#f47230", MUTED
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
DASHED = (0, (4, 2.7))


def cost_quality(path: Path, curves: Mapping[str, Floats], strong_share: float) -> None:
    """Left: accuracy against cost. Right: the router's gain over random, with its interval."""
    at = round(strong_share * (len(curves["share"]) - 1))
    with plt.rc_context(STYLE):
        figure, (left, right) = plt.subplots(1, 2, figsize=(10, 4.2))
        left.plot(curves["oracle_cost"], curves["oracle"], color=ORACLE, label="Oracle")
        left.plot(curves["router_cost"], curves["router"], color=ROUTER, label="Router")
        left.plot(
            curves["random_cost"], curves["random"], color=RANDOM, lw=1.5, ls=DASHED, label="Random"
        )
        for end, name, offset, align in (
            (0, "Always weak", (10, -4), "left"),
            (-1, "Always strong", (10, -4), "left"),
        ):
            point = (curves["random_cost"][end], curves["random"][end])
            left.plot(*point, "o", ms=8, color=INK, mec="white", mew=2, zorder=5)
            left.annotate(name, point, offset, textcoords="offset points", ha=align, color=INK)
        chosen = (curves["router_cost"][at], curves["router"][at])
        left.plot(*chosen, "o", ms=9, color=ROUTER, mec="white", mew=2, zorder=5)
        left.annotate(
            "Default threshold", chosen, (-4, 10), textcoords="offset points", ha="right", color=INK
        )
        left.set(title="Accuracy against cost", xlabel="US$ per 1,000 questions", ylabel="Accuracy")
        left.set_xlim(right=curves["random_cost"][-1] * 1.3)
        left.yaxis.set_major_locator(MultipleLocator(0.05))
        left.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        left.legend(loc="lower right", bbox_to_anchor=(1, 0.06))

        share = curves["share"]
        right.fill_between(
            share,
            curves["gain_low"] * 100,
            curves["gain_high"] * 100,
            color=ROUTER,
            alpha=0.12,
            lw=0,
        )
        right.plot(share, curves["gain"] * 100, color=ROUTER)
        right.axhline(0, color=RANDOM, lw=1.5, ls=DASHED)
        right.plot(share[at], curves["gain"][at] * 100, "o", ms=9, color=ROUTER, mec="white", mew=2)
        right.set(
            title="Gain over random routing (band: 95% interval)",
            xlabel="Share of questions sent to the strong model",
            ylabel="Accuracy points",
        )
        right.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        _save(figure, path)


def calibration(path: Path, bins: Sequence[Mapping[str, float]]) -> None:
    predicted, observed = ([b[key] for b in bins] for key in ("predicted", "observed"))
    top = max(*predicted, *observed) * 1.1
    with plt.rc_context(STYLE):
        figure, axis = plt.subplots(figsize=(4.8, 4.4))
        axis.plot([0, top], [0, top], color=RANDOM, lw=1.5, ls=DASHED)
        axis.annotate(
            "Perfect",
            (top * 0.93, top * 0.93),
            (-6, 4),
            textcoords="offset points",
            ha="right",
            color=MUTED,
        )
        axis.plot(predicted, observed, "o", ms=8, color=ROUTER)
        axis.set(
            title="Calibration on the test split (tenths of questions)",
            xlabel="Mean predicted probability",
            ylabel="Share where only strong was right",
            xlim=(0, top),
            ylim=(0, top),
        )
        for side in (axis.xaxis, axis.yaxis):
            side.set_major_formatter(PercentFormatter(1, decimals=0))
        _save(figure, path)


def learning_curve(path: Path, points: Sequence[Mapping[str, Sequence[float]]]) -> None:
    rows = [float(np.mean(p["rows"])) for p in points]
    with plt.rc_context(STYLE):
        figure, axis = plt.subplots(figsize=(5.6, 4))
        axis.fill_between(
            rows,
            [min(p["auc"]) for p in points],
            [max(p["auc"]) for p in points],
            color=ROUTER,
            alpha=0.12,
            lw=0,
        )
        axis.plot(rows, [np.mean(p["auc"]) for p in points], "o-", ms=8, color=ROUTER)
        axis.set(
            title="Learning curve (band: range over 5 random subsets)",
            xlabel="Training questions",
            ylabel="AUC on validation",
            xlim=(0, None),
        )
        axis.xaxis.set_major_formatter("{x:,.0f}")
        _save(figure, path)


def _save(figure: Any, path: Path) -> None:
    figure.tight_layout()
    # A fixed Software entry keeps the file identical across matplotlib versions' metadata.
    figure.savefig(path, dpi=150, metadata={"Software": None})
    plt.close(figure)
