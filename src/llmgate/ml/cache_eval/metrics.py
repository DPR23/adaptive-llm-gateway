"""Cache quality metrics over labelled pairs, with a bootstrap that resamples whole groups.

Every rate is a function of four counts held on the last axis: duplicates served (true hits),
non-duplicates served (false hits), all duplicates, all non-duplicates. The same functions therefore
work on one row of counts and on one row per bootstrap resample.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

from llmgate.ml.cache_eval.data import BoolArray, FloatArray, IntArray


def group_counts(served: BoolArray, duplicate: BoolArray, group: IntArray) -> FloatArray:
    """One row of the four counts per group."""
    _, row = np.unique(group, return_inverse=True)
    columns = (served & duplicate, served & ~duplicate, duplicate, ~duplicate)
    return np.stack([np.bincount(row, weights=c) for c in columns], axis=1)


def hit_rate(counts: FloatArray) -> FloatArray:
    """Share of all lookups that are served from the cache."""
    return _ratio(counts[..., 0] + counts[..., 1], counts[..., 2] + counts[..., 3])


def recall(counts: FloatArray) -> FloatArray:
    """Share of duplicates that are served."""
    return _ratio(counts[..., 0], counts[..., 2])


def false_accept_rate(counts: FloatArray) -> FloatArray:
    """Share of non-duplicates that are served. Does not depend on the duplicate rate."""
    return _ratio(counts[..., 1], counts[..., 3])


def false_hit_rate(counts: FloatArray, duplicate_rate: float | None = None) -> FloatArray:
    """Share of served hits that are wrong (1 - precision); NaN when nothing is served.

    ``duplicate_rate`` replaces the dataset's own share of duplicates with an assumed one.
    """
    if duplicate_rate is None:
        return _ratio(counts[..., 1], counts[..., 0] + counts[..., 1])
    wrong = (1 - duplicate_rate) * false_accept_rate(counts)
    return _ratio(wrong, wrong + duplicate_rate * recall(counts))


def _ratio(numerator: FloatArray, denominator: FloatArray) -> FloatArray:
    with np.errstate(invalid="ignore"):
        return np.asarray(numerator / denominator, dtype=np.float64)


def zero_event_upper_bound(trials: int) -> float:
    """Exact one-sided 95% upper bound on a rate after seeing 0 events in ``trials``."""
    return float(1 - 0.05 ** (1 / trials))


def choose_threshold(grid: FloatArray, false_hit_rates: FloatArray, limit: float) -> float | None:
    """Lowest threshold from which every higher one also keeps the false-hit rate within limit.

    ``grid`` is ascending. An undefined rate (nothing served) is within any limit.
    """
    too_high = np.flatnonzero(false_hit_rates > limit)
    first = too_high[-1] + 1 if len(too_high) else 0
    return float(grid[first]) if first < len(grid) else None


def bootstrap_weights(groups: int, resamples: int, seed: int) -> IntArray:
    """How often each group is drawn in each resample (resamples x groups)."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(groups, np.full(groups, 1 / groups), size=resamples)


def interval(samples: FloatArray) -> tuple[float, float]:
    """95% percentile interval. Resamples in which the rate is undefined are ignored."""
    low, high = np.nanquantile(samples, [0.025, 0.975])
    return float(low), float(high)


def roc_auc_samples(
    scores: FloatArray, duplicate: BoolArray, group: IntArray, weights: IntArray
) -> FloatArray:
    _, row = np.unique(group, return_inverse=True)
    return np.array([roc_auc_score(duplicate, scores, sample_weight=w[row]) for w in weights])
