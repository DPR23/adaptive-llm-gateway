"""Detects when live router scores stop looking like the scores the router was tuned on."""

from __future__ import annotations

import math
from bisect import bisect_right
from collections import deque
from collections.abc import Sequence
from statistics import NormalDist

import numpy as np

BINS = 10
# psi() is read continuously, not once. In 40 simulated streams of 100,000 requests without drift,
# a 0.999 quantile gave a false alarm in 21 and this one in 3 (tests/unit/test_routing_drift.py).
ALERT_CONFIDENCE = 0.9999


class DriftMonitor:
    """Population Stability Index of the last ``window`` scores against a reference sample.

    Known weakness: PSI is positive even without drift. Under no drift it follows roughly
    ``(1/window + 1/len(reference)) * chi2(bins - 1)``, so its noise floor depends on the sample
    size: with a window of 1000 and 3000 reference scores the mean is 0.012, not 0. A fixed
    cut-off such as 0.1 is noise at a window of 100 and blind to real shifts at 1000, so compare
    ``psi()`` with ``alert_threshold``, which assumes independent requests; bursts of similar
    prompts raise the floor further. PSI sees scores only: if the same score starts to mean
    something else, only the holdout experiment can tell.
    """

    def __init__(self, reference: Sequence[float], *, window: int = 1000) -> None:
        values = np.asarray(reference, dtype=np.float64)
        # Edges are observed values and bins are [edge, next edge), so every bin holds at least
        # one reference score. Tied quantiles collapse into one edge, hence into fewer bins.
        cuts = np.quantile(values, np.arange(1, BINS) / BINS, method="higher")
        edges = np.unique(cuts[cuts > np.min(values)])
        if len(edges) == 0:
            raise ValueError("reference scores need more than one distinct value")
        counts = np.bincount(np.searchsorted(edges, values, side="right"))
        self._edges: list[float] = edges.tolist()
        self._expected: list[float] = (counts / len(values)).tolist()
        self._window = window
        self._recent: deque[int] = deque()
        self._counts = [0] * len(self._expected)
        self.alert_threshold = _null_quantile(
            len(self._expected), window, len(values), ALERT_CONFIDENCE
        )

    def observe(self, score: float) -> None:
        """Constant time: one binary search over the edges and two counter updates."""
        index = bisect_right(self._edges, score)
        self._recent.append(index)
        self._counts[index] += 1
        if len(self._recent) > self._window:
            self._counts[self._recent.popleft()] -= 1

    def psi(self) -> float | None:
        """None until the window is full: a shorter sample has a higher noise floor."""
        if len(self._recent) < self._window:
            return None
        total = 0.0
        for count, expected in zip(self._counts, self._expected, strict=True):
            # One extra observation spread like the reference keeps an empty bin's log finite
            # without moving the result towards or away from drift.
            actual = (count + expected) / (self._window + 1)
            total += (actual - expected) * math.log(actual / expected)
        return total


def _null_quantile(bins: int, window: int, reference_size: int, confidence: float) -> float:
    """What PSI stays below without drift, using the Wilson-Hilferty chi-square quantile."""
    df = bins - 1
    spread = 2 / (9 * df)
    chi2 = df * (1 - spread + NormalDist().inv_cdf(confidence) * math.sqrt(spread)) ** 3
    return chi2 * (1 / window + 1 / reference_size)
