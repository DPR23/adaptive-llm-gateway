"""Metrics for a router: what quality it buys for a given share of strong-model calls."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
from sklearn.metrics import roc_auc_score

from llmgate.ml.router.dataset import Bools, Strings

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]


@dataclass(frozen=True)
class Outcomes:
    """Per-question correctness of both models, and the related-prompt group of each question."""

    weak: Bools
    strong: Bools
    group: Ints

    def take(self, rows: Ints) -> Outcomes:
        return Outcomes(self.weak[rows], self.strong[rows], self.group[rows])

    @property
    def needs_strong(self) -> Bools:
        return self.strong & ~self.weak


def quality_curve(scores: Floats, outcomes: Outcomes) -> Floats:
    """Accuracy when the k highest-scoring questions go to strong, for k = 0..n.

    Tied scores share their average gain, so a coarse score earns nothing from row order.
    """
    gain = outcomes.strong.astype(np.float64) - outcomes.weak
    _, tie = np.unique(-scores, return_inverse=True)
    expected = np.bincount(tie, weights=gain) / np.bincount(tie)
    steps = expected[tie][np.argsort(-scores, kind="stable")]
    curve = np.concatenate([[0.0], np.cumsum(steps)]) / len(scores) + outcomes.weak.mean()
    return np.asarray(curve, dtype=np.float64)


def random_curve(outcomes: Outcomes) -> Floats:
    """Expected accuracy of routing the same shares at random: a straight line."""
    n = len(outcomes.weak)
    return np.linspace(float(outcomes.weak.mean()), float(outcomes.strong.mean()), n + 1)


def at_share(curve: Floats, share: float) -> float:
    return float(curve[round(share * (len(curve) - 1))])


def area_gain(scores: Floats, outcomes: Outcomes) -> float:
    """Accuracy above random routing, averaged over every share from 0 to 1."""
    return float(np.mean(quality_curve(scores, outcomes) - random_curve(outcomes)))


def gap_recovered(scores: Floats, outcomes: Outcomes, share: float) -> float:
    """Share of the always-weak to always-strong accuracy gap closed at this strong share."""
    curve = quality_curve(scores, outcomes)
    return (at_share(curve, share) - float(curve[0])) / float(curve[-1] - curve[0])


def oracle_scores(outcomes: Outcomes) -> Floats:
    """A router that knows the outcomes: strong only where it helps, weak where it would hurt."""
    return outcomes.strong.astype(np.float64) - outcomes.weak


def auc(scores: Floats, outcomes: Outcomes) -> float:
    return float(roc_auc_score(outcomes.needs_strong, scores))


@dataclass(frozen=True)
class CalibrationBin:
    predicted: float
    observed: float
    count: int


def calibration_bins(scores: Floats, labels: Bools, bins: int = 10) -> list[CalibrationBin]:
    """Equal-count bins, so every bin's observed rate rests on the same amount of data."""
    return [
        CalibrationBin(float(scores[rows].mean()), float(labels[rows].mean()), len(rows))
        for rows in np.array_split(np.argsort(scores, kind="stable"), bins)
    ]


def calibration_error(scores: Floats, labels: Bools, bins: int = 10) -> float:
    """Expected calibration error: mean |predicted - observed| over the bins."""
    parts = calibration_bins(scores, labels, bins)
    return sum(b.count * abs(b.predicted - b.observed) for b in parts) / len(scores)


def within_subject_auc(scores: Floats, outcomes: Outcomes, subject: Strings) -> float:
    """AUC over pairs from the same subject only: 0.5 means the router knows nothing but topics."""
    concordant = pairs = 0.0
    for name in np.unique(subject):
        rows = np.flatnonzero(subject == name)
        positives = int(outcomes.needs_strong[rows].sum())
        weight = positives * (len(rows) - positives)
        if weight:
            concordant += weight * auc(scores[rows], outcomes.take(rows))
            pairs += weight
    return concordant / pairs


def bootstrap(
    statistic: Callable[[Ints], float | Floats], group: Ints, *, seed: int, draws: int = 1000
) -> tuple[Floats, Floats]:
    """95% percentile interval, resampling related-prompt groups rather than single questions.

    Computing two routers inside one ``statistic`` pairs them on the same resampled questions.
    """
    rng = np.random.default_rng(seed)
    groups, index = np.unique(group, return_inverse=True)
    total = len(groups)
    values = []
    for _ in range(draws):
        copies = rng.multinomial(total, np.full(total, 1 / total))
        values.append(statistic(np.repeat(np.arange(len(group)), copies[index])))
    low, high = np.percentile(np.array(values), [2.5, 97.5], axis=0)
    return low, high


def with_interval(statistic: Callable[[Ints], float], group: Ints, *, seed: int) -> dict[str, Any]:
    low, high = bootstrap(statistic, group, seed=seed)
    return {"value": statistic(np.arange(len(group))), "ci95": [float(low), float(high)]}
