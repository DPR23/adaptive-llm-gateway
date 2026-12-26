"""Everything decided before the test split is read: candidate, fit, calibration, threshold."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression

from llmgate.embeddings.minilm import MiniLMEmbedder
from llmgate.ml.router.candidates import CANDIDATES, Inputs, handcrafted, linear
from llmgate.ml.router.dataset import Bools, RoutingData
from llmgate.ml.router.evaluate import (
    Floats,
    Ints,
    Outcomes,
    area_gain,
    auc,
    calibration_error,
    gap_recovered,
    quality_curve,
    with_interval,
)
from llmgate.routing.model import RouterModel

# The default threshold is the cheapest one that closes this much of the weak-to-strong gap.
TARGET_GAP = 0.8
HISTOGRAM_BINS = 50

Json = dict[str, Any]


@dataclass(frozen=True)
class Experiment:
    data: RoutingData
    embeddings: Floats
    seed: int

    def outcomes(self, rows: Ints) -> Outcomes:
        everything = Outcomes(self.data.weak_correct, self.data.strong_correct, self.data.group)
        return everything.take(rows)

    def score(self, model: RouterModel, rows: Ints) -> Floats:
        prompts = [self.data.prompts[i] for i in rows]
        return model.score(prompts, self.embeddings[rows].astype(np.float32))


def cached_embeddings(texts: Sequence[str], cache: Path) -> Floats:
    """The gateway's own embedder, so training and serving cannot disagree on the input."""
    key = "\0".join([MiniLMEmbedder.version, *texts]).encode()
    path = cache / f"embeddings-{hashlib.sha256(key).hexdigest()[:16]}.npy"
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        np.save(path, MiniLMEmbedder(threads=2).embed_sync(texts))
    return np.asarray(np.load(path), dtype=np.float64)


def compare_candidates(experiment: Experiment) -> tuple[Json, str, float]:
    """Validation results, the chosen candidate and its regularisation setting."""
    data = experiment.data
    inputs = Inputs(
        data.prompts, experiment.embeddings, handcrafted(data.prompts), data.needs_strong
    )
    train, validation = data.rows("train"), data.rows("validation")
    outcomes = experiment.outcomes(validation)
    settings: dict[str, float] = {}
    scores: dict[str, Floats] = {}
    for name, (fit, grid) in CANDIDATES.items():
        tried = {setting: fit(inputs, train, setting)[validation] for setting in grid}
        settings[name] = max(tried, key=lambda setting: area_gain(tried[setting], outcomes))
        scores[name] = tried[settings[name]]
    best = scores[max(scores, key=lambda name: area_gain(scores[name], outcomes))]

    def behind_best(s: Floats, r: Ints) -> float:
        return area_gain(best[r], outcomes.take(r)) - area_gain(s[r], outcomes.take(r))

    report: Json = {
        name: {
            "setting": settings[name],
            "auc": auc(s, outcomes),
            "area_gain": area_gain(s, outcomes),
            "behind_best": with_interval(
                lambda r, s=s: behind_best(s, r),  # type: ignore[misc]
                outcomes.group,
                seed=experiment.seed,
            ),
        }
        for name, s in scores.items()
    }
    # Simplest first; an interval that reaches zero means "not measurably worse than the best".
    chosen = next(name for name in CANDIDATES if report[name]["behind_best"]["ci95"][0] <= 0)
    return report, chosen, settings[chosen]


def platt(logits: Floats, labels: Bools) -> tuple[float, float]:
    """Slope and intercept that turn held-out logits into calibrated ones."""
    fitted = LogisticRegression(alpha=0.0).fit(logits.reshape(-1, 1), labels)
    return float(fitted.coef_[0, 0]), float(fitted.intercept_[0])


def fit_router(
    experiment: Experiment, train: Ints, validation: Ints, alpha: float
) -> tuple[RouterModel, Json]:
    """Weights come from ``train``; calibration and threshold from ``validation``."""
    labels = experiment.data.needs_strong
    fitted = linear(experiment.embeddings, labels, train, alpha)
    logits = np.asarray(fitted.decision_function(experiment.embeddings[validation]))
    slope, offset = platt(logits, labels[validation])
    scores = 1 / (1 + np.exp(-(slope * logits + offset)))

    outcomes = experiment.outcomes(validation)
    curve = quality_curve(scores, outcomes)
    calls = int(np.argmax(curve >= curve[0] + TARGET_GAP * (curve[-1] - curve[0])))
    histogram, _ = np.histogram(scores, bins=HISTOGRAM_BINS, range=(0, 1))
    # Everything a score depends on, so two models with the same version give the same scores.
    parameters = np.array([*fitted.coef_[0], fitted.intercept_[0], slope, offset])
    model = RouterModel(
        version=f"minilm-lr-{hashlib.sha256(parameters.tobytes()).hexdigest()[:8]}",
        embedder_version=MiniLMEmbedder.version,
        weights=fitted.coef_[0],
        intercept=float(fitted.intercept_[0]),
        calibration=(slope, offset),
        default_threshold=float(np.sort(scores)[-calls]),
        reference_histogram=(histogram / len(scores)).tolist(),
        reference_size=len(scores),
    )
    return model, {
        "threshold": model.default_threshold,
        "strong_share": calls / len(scores),
        "gap_recovered": gap_recovered(scores, outcomes, calls / len(scores)),
        "calibration_error_before_platt": calibration_error(
            1 / (1 + np.exp(-logits)), outcomes.needs_strong
        ),
        "calibration_error_after_platt": calibration_error(scores, outcomes.needs_strong),
    }


def learning_curve(experiment: Experiment, alpha: float, repeats: int = 5) -> list[Json]:
    """Validation metrics for growing random shares of the training groups."""
    data = experiment.data
    train, validation = data.rows("train"), data.rows("validation")
    outcomes = experiment.outcomes(validation)
    groups = np.unique(data.group[train])
    points: list[Json] = []
    for share in (0.05, 0.1, 0.2, 0.4, 0.7, 1.0):
        point: Json = {"rows": [], "auc": [], "area_gain": []}
        for repeat in range(repeats if share < 1 else 1):
            rng = np.random.default_rng([experiment.seed, repeat])
            kept = rng.choice(groups, size=round(share * len(groups)), replace=False)
            subset = train[np.isin(data.group[train], kept)]
            fitted = linear(experiment.embeddings, data.needs_strong, subset, alpha)
            scores = np.asarray(fitted.decision_function(experiment.embeddings[validation]))
            point["rows"].append(len(subset))
            point["auc"].append(auc(scores, outcomes))
            point["area_gain"].append(area_gain(scores, outcomes))
        points.append(point)
    return points
