"""Load RouteLLM's per-question outcomes and split them without leaking between splits."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd

WEAK_COLUMN = "mistralai/Mixtral-8x7B-Instruct-v0.1"
STRONG_COLUMN = "gpt-4-1106-preview"
GSM8K = "gsm8k"
SPLITS = ("train", "validation", "test")

# Two prompts sharing this many consecutive words are treated as related.
SHINGLE_WORDS = 12
# Phrases found in more prompts than this are exam boilerplate, not a shared passage.
BOILERPLATE_PROMPTS = 20

_WORD = re.compile(r"[a-z0-9]+")

Bools = npt.NDArray[np.bool_]
Strings = npt.NDArray[np.str_]


@dataclass(frozen=True)
class RoutingData:
    """Parallel arrays, one entry per unique prompt."""

    prompts: list[str]
    domain: Strings
    weak_correct: Bools
    strong_correct: Bools
    group: npt.NDArray[np.int64]
    split: Strings
    # Mean length of the weak and the strong model's GSM8K answers. MMLU files hold no answer text.
    answer_chars: tuple[float, float]

    @property
    def needs_strong(self) -> Bools:
        """The label: only the strong model answers correctly."""
        return self.strong_correct & ~self.weak_correct

    @property
    def is_gsm8k(self) -> Bools:
        return np.asarray(self.domain == GSM8K)

    def rows(self, split: str) -> npt.NDArray[np.int64]:
        return np.flatnonzero(self.split == split)


def load(root: Path, *, seed: int) -> RoutingData:
    frames = [
        pd.read_csv(path).assign(domain=path.stem.removeprefix("mmlu_"))
        for path in sorted((root / "mmlu").glob("mmlu_*.csv"))
    ]
    gsm8k = pd.read_csv(root / "gsm8k_responses.csv").assign(domain=GSM8K)
    frames.append(gsm8k)
    frame = pd.concat(frames, ignore_index=True)
    # 105 MMLU prompts appear twice, a few with different outcomes. Keep the first of each.
    frame = frame.drop_duplicates("prompt").reset_index(drop=True)
    prompts = frame["prompt"].tolist()
    domain = np.array(frame["domain"].tolist())
    group = related_groups(prompts)
    return RoutingData(
        prompts=prompts,
        domain=domain,
        weak_correct=frame[WEAK_COLUMN].to_numpy(dtype=bool),
        strong_correct=frame[STRONG_COLUMN].to_numpy(dtype=bool),
        group=group,
        split=assign_splits(group, domain, seed=seed),
        answer_chars=(
            float(gsm8k[f"{WEAK_COLUMN}_response"].str.len().mean()),
            float(gsm8k[f"{STRONG_COLUMN}_response"].str.len().mean()),
        ),
    )


def _shingles(words: Sequence[str]) -> list[str]:
    # Shorter texts have no full shingle; the whole text is then the only key.
    starts = range(max(len(words) - SHINGLE_WORDS + 1, 1))
    return [" ".join(words[i : i + SHINGLE_WORDS]) for i in starts]


def _without_boilerplate(texts: Sequence[list[str]]) -> list[list[str]]:
    """Drop every word covered by a phrase that very many prompts share."""
    frequency = Counter(key for words in texts for key in set(_shingles(words)))
    kept = []
    for words in texts:
        covered = np.zeros(len(words), dtype=bool)
        for i, key in enumerate(_shingles(words)):
            if frequency[key] > BOILERPLATE_PROMPTS:
                covered[i : i + SHINGLE_WORDS] = True
        kept.append([word for word, skip in zip(words, covered, strict=True) if not skip])
    return kept


def related_groups(prompts: Sequence[str]) -> npt.NDArray[np.int64]:
    """Give prompts that share a passage, directly or through a chain, the same group id.

    Without the boilerplate step, one exam template would chain hundreds of unrelated questions
    into a single group and force a whole subject into one split.
    """
    texts = _without_boilerplate([_WORD.findall(prompt.lower()) for prompt in prompts])
    parent = list(range(len(prompts)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first_seen: dict[str, int] = {}
    for i, words in enumerate(texts):
        for key in _shingles(words):
            parent[find(i)] = find(first_seen.setdefault(key, i))
    return np.array([find(i) for i in range(len(prompts))], dtype=np.int64)


def assign_splits(
    group: npt.NDArray[np.int64],
    domain: Strings,
    *,
    seed: int,
    fractions: tuple[float, float, float] = (0.6, 0.2, 0.2),
) -> Strings:
    """Assign whole groups to splits, keeping each domain close to the requested fractions."""
    rng = np.random.default_rng(seed)
    members: defaultdict[int, list[int]] = defaultdict(list)
    for i, g in enumerate(group):
        members[int(g)].append(i)
    by_domain: defaultdict[str, list[list[int]]] = defaultdict(list)
    for rows in members.values():
        by_domain[str(domain[rows[0]])].append(rows)

    split = np.empty(len(group), dtype="<U10")
    for name in sorted(by_domain):
        groups = by_domain[name]
        rng.shuffle(groups)
        # Largest first, each to the split furthest below its quota; the shuffle breaks ties.
        groups.sort(key=len, reverse=True)
        quota = np.array(fractions) * sum(map(len, groups))
        for rows in groups:
            choice = int(np.argmax(quota))
            split[rows] = SPLITS[choice]
            quota[choice] -= len(rows)
    return split
