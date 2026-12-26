"""Labelled question pairs, and a split that keeps every source question on one side."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]


@dataclass(frozen=True)
class Pairs:
    """``cached`` is question_1, ``query`` is question_2; ``group`` numbers the distinct cached."""

    cached: list[str]
    query: list[str]
    duplicate: BoolArray
    group: IntArray

    def __len__(self) -> int:
        return len(self.cached)

    def subset(self, mask: BoolArray) -> Pairs:
        rows = np.flatnonzero(mask)
        return Pairs(
            [self.cached[i] for i in rows],
            [self.query[i] for i in rows],
            self.duplicate[rows],
            self.group[rows],
        )


def load_pairs(path: str | Path) -> Pairs:
    with Path(path).open(encoding="utf-8", newline="") as handle:
        rows = [(cached, query, label) for _, cached, query, label in csv.reader(handle)]
    ids: dict[str, int] = {}
    group = [ids.setdefault(cached, len(ids)) for cached, _, _ in rows]
    return Pairs(
        [cached for cached, _, _ in rows],
        [query for _, query, _ in rows],
        np.array([label == "1" for _, _, label in rows]),
        np.array(group, dtype=np.int64),
    )


def split_by_group(group: IntArray, tuning_fraction: float, seed: int) -> BoolArray:
    """True where the row belongs to the tuning split."""
    groups = np.unique(group)
    np.random.default_rng(seed).shuffle(groups)
    return np.isin(group, groups[: round(len(groups) * tuning_fraction)])
