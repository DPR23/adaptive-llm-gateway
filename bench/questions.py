"""Real question texts for the load. They are read from data/raw/routellm and never written."""

from __future__ import annotations

import itertools
from collections.abc import Iterator
from functools import cache

import numpy as np

from bench.stack import ROOT
from llmgate.ml.router import dataset

# How people pad a question they ask again. All of them keep its meaning.
REWORDINGS = ("{} Thanks!", "Hi, {}", "Please answer this: {}", "{} Explain briefly.")


@cache
def routing_data() -> dataset.RoutingData:
    root = ROOT / "data" / "raw" / "routellm"
    if not (root / "gsm8k_responses.csv").exists():
        raise SystemExit("run scripts/download_routing_data.py first")
    # Seed 0 is the split the shipped router was trained with.
    return dataset.load(root, seed=0)


class Questions:
    """Hands out each question once, so that none is answered from the cache by accident."""

    def __init__(self, seed: int) -> None:
        prompts = routing_data().prompts
        order = np.random.default_rng(seed).permutation(len(prompts))
        self._next: Iterator[str] = (prompts[i] for i in order)

    def take(self, count: int) -> list[str]:
        taken = list(itertools.islice(self._next, count))
        if len(taken) < count:
            raise RuntimeError("out of distinct questions: use a lower rate or a shorter run")
        return taken


def cycle(questions: list[str], count: int) -> list[str]:
    return list(itertools.islice(itertools.cycle(questions), count))
