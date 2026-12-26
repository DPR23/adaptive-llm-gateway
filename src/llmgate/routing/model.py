"""Serving side of the trained router: numpy arrays in, calibrated probabilities out."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt

from llmgate.interfaces import Vector

FORMAT = 1
WEIGHTS_FILE = "router.npz"
METADATA_FILE = "router.json"

Floats = npt.NDArray[np.float64]


class RouterModel:
    """Logistic regression over a sentence embedding, followed by Platt calibration.

    Stored as plain arrays plus JSON, not as a pickled estimator: unpickling can execute code,
    breaks across scikit-learn versions, and would make the gateway depend on scikit-learn.
    """

    def __init__(
        self,
        *,
        version: str,
        embedder_version: str,
        weights: Floats,
        intercept: float,
        calibration: tuple[float, float],
        default_threshold: float,
        reference_histogram: Sequence[float],
        reference_size: int,
    ) -> None:
        self.version = version
        # Scores mean nothing for vectors from another embedder, even one of the same size.
        self.embedder_version = embedder_version
        self.default_threshold = default_threshold
        # Share of held-out scores in each of N equal-width bins over [0, 1]; sums to 1.
        self.reference_histogram = tuple(reference_histogram)
        # How many scores that was: the noise floor of any comparison with it depends on this.
        self.reference_size = reference_size
        self._weights = weights
        self._intercept = intercept
        self._calibration = calibration

    def score(self, texts: Sequence[str], embeddings: Vector) -> Floats:
        """Calibrated P(strong right and weak wrong), one value per row of ``embeddings``.

        ``texts`` is part of the DifficultyModel protocol; this model reads only the embedding.
        """
        slope, offset = self._calibration
        logits = embeddings.astype(np.float64) @ self._weights + self._intercept
        return np.asarray(1.0 / (1.0 + np.exp(-(slope * logits + offset))))

    @classmethod
    def load(cls, path: str | Path) -> RouterModel:
        root = Path(path)
        meta = json.loads((root / METADATA_FILE).read_text(encoding="utf-8"))
        if meta["format"] != FORMAT:
            raise ValueError(f"{root} has format {meta['format']}, expected {FORMAT}; retrain it")
        with np.load(root / WEIGHTS_FILE, allow_pickle=False) as arrays:
            weights, intercept = arrays["weights"], float(arrays["intercept"])
        return cls(
            version=meta["version"],
            embedder_version=meta["embedder_version"],
            weights=weights,
            intercept=intercept,
            calibration=(meta["calibration"]["slope"], meta["calibration"]["intercept"]),
            default_threshold=meta["default_threshold"],
            reference_histogram=meta["reference_histogram"],
            reference_size=meta["reference_size"],
        )

    def save(self, path: str | Path, provenance: Mapping[str, object]) -> None:
        """``provenance`` is for people reading the file; ``load`` ignores it."""
        root = Path(path)
        root.mkdir(parents=True, exist_ok=True)
        np.savez(root / WEIGHTS_FILE, weights=self._weights, intercept=self._intercept)
        slope, offset = self._calibration
        meta = {
            "format": FORMAT,
            "version": self.version,
            "embedder_version": self.embedder_version,
            "calibration": {"slope": slope, "intercept": offset},
            "default_threshold": self.default_threshold,
            "reference_histogram": self.reference_histogram,
            "reference_size": self.reference_size,
            "provenance": provenance,
        }
        (root / METADATA_FILE).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
