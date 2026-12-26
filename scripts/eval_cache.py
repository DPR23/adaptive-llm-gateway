"""Measure how often the semantic cache would serve a wrong answer, and choose its threshold.

    python scripts/download_model.py
    python scripts/download_mqp.py
    python scripts/eval_cache.py

Writes reports/cache/metrics.json and two figures. Takes about two minutes.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import timeit
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from llmgate.cache.guards import conflicts
from llmgate.config import CacheConfig
from llmgate.embeddings.hashing import HashEmbedder
from llmgate.embeddings.minilm import MiniLMEmbedder
from llmgate.interfaces import Embedder
from llmgate.ml.cache_eval import metrics as m
from llmgate.ml.cache_eval import plots
from llmgate.ml.cache_eval.data import (
    BoolArray,
    FloatArray,
    IntArray,
    Pairs,
    load_pairs,
    split_by_group,
)
from llmgate.ml.cache_eval.edits import EDITS, edited_pairs

Rate = Callable[[FloatArray], FloatArray]

SEED = 0
RESAMPLES = 2000
GRID = np.round(np.arange(0.50, 1.00, 0.01), 2)
REPORTED = (0.75, 0.80, 0.84, 0.86, 0.88, 0.90, 0.92, 0.94)
DUPLICATE_RATES = (0.5, 0.3, 0.2, 0.1, 0.05)
# The selection rule, fixed before the test split was scored.
MAX_FALSE_HIT_RATE = 0.05
ASSUMED_DUPLICATE_RATE = 0.2
VETOED = -1.0

# Written for this report; not taken from any dataset.
EXAMPLES = (
    (
        "How much ibuprofen can an adult take in a day?",
        "What is the daily ibuprofen limit for adults?",
    ),
    ("Is 5 mg of melatonin safe?", "Is 50 mg of melatonin safe?"),
    ("Should I take this pill with food?", "Should I not take this pill with food?"),
    ("How do I enable two-factor login?", "How do I disable two-factor login?"),
    ("What does `git reset` do?", "What does `git revert` do?"),
    ("How do I install Redis on Ubuntu?", "How do I install Redis on Fedora?"),
    ("What is the capital of Australia?", "What is the capital of Austria?"),
)


def similarity(embedder: Embedder, a: list[str], b: list[str]) -> FloatArray:
    async def embed() -> FloatArray:
        left, right = await embedder.embed(a), await embedder.embed(b)
        return np.asarray((left * right).sum(axis=1), dtype=np.float64)

    return asyncio.run(embed())


def allowed(pairs: Pairs, **options: float) -> BoolArray:
    return np.array(
        [conflicts(q, c, **options) is None for q, c in zip(pairs.query, pairs.cached, strict=True)]
    )


def with_interval(value: Any, samples: FloatArray) -> dict[str, float | None]:
    low, high = m.interval(samples)
    return {"value": None if np.isnan(value) else float(value), "low": low, "high": high}


def estimate(rate: Rate, total: FloatArray, resampled: FloatArray) -> dict[str, float | None]:
    result = with_interval(rate(total), rate(resampled))
    if total[1] == 0:
        # A bootstrap cannot draw a false hit that never happened, so its interval would end at 0.
        # End it at the exact one-sided 95% bound instead.
        ceiling = total + np.array([0, m.zero_event_upper_bound(int(total[3])) * total[3], 0, 0])
        result["high"] = max(result["high"] or 0.0, float(rate(ceiling)))
    return result


def curve(scores: FloatArray, pairs: Pairs) -> FloatArray:
    """Counts at every grid threshold: thresholds x groups x 4."""
    return np.stack([m.group_counts(scores >= t, pairs.duplicate, pairs.group) for t in GRID])


def choose(counts: FloatArray, duplicate_rate: float) -> float | None:
    return m.choose_threshold(GRID, m.false_hit_rate(counts, duplicate_rate), MAX_FALSE_HIT_RATE)


def at_threshold(scores: FloatArray, pairs: Pairs, weights: IntArray, t: float) -> dict[str, Any]:
    counts = m.group_counts(scores >= t, pairs.duplicate, pairs.group)
    total, resampled = counts.sum(axis=0), weights @ counts
    rates: dict[str, Rate] = {
        "hit_rate": m.hit_rate,
        "recall": m.recall,
        "false_accept_rate": m.false_accept_rate,
        "false_hit_rate": m.false_hit_rate,
    }
    row: dict[str, Any] = {"threshold": t, "true_hits": int(total[0]), "false_hits": int(total[1])}
    row |= {name: estimate(rate, total, resampled) for name, rate in rates.items()}
    row["false_hit_rate_if_duplicate_rate"] = {
        str(r): estimate(partial(m.false_hit_rate, duplicate_rate=r), total, resampled)
        for r in DUPLICATE_RATES
    }
    return row


def choose_on_tuning(tuning: Pairs, scores: dict[str, FloatArray]) -> dict[str, Any]:
    result: dict[str, Any] = {"threshold": {}}
    for name, values in scores.items():
        total = curve(values, tuning).sum(axis=1)
        result["threshold"][name] = {str(r): choose(total, r) for r in DUPLICATE_RATES}
    counts = curve(scores["minilm+guards"], tuning)
    weights = m.bootstrap_weights(counts.shape[1], RESAMPLES, SEED)
    picks = [choose(np.einsum("g,tgk->tk", w, counts), ASSUMED_DUPLICATE_RATE) for w in weights]
    result["threshold_interval"] = m.interval(np.array(picks, dtype=np.float64))

    result["min_overlap_sweep"] = []
    for min_overlap in (0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
        vetoed = ~allowed(tuning, min_overlap=min_overlap)
        row: dict[str, Any] = {"min_overlap": min_overlap}
        for t in (0.80, 0.86, 0.92):
            hit = scores["minilm"] >= t
            row[str(t)] = {
                "true_hits": int((hit & tuning.duplicate).sum()),
                "true_hits_lost": int((hit & vetoed & tuning.duplicate).sum()),
                "false_hits": int((hit & ~tuning.duplicate).sum()),
                "false_hits_removed": int((hit & vetoed & ~tuning.duplicate).sum()),
            }
        result["min_overlap_sweep"].append(row)
    return result


def report_on_test(
    test: Pairs, scores: dict[str, FloatArray], chosen: dict[str, float]
) -> dict[str, Any]:
    weights = m.bootstrap_weights(len(np.unique(test.group)), RESAMPLES, SEED)
    result: dict[str, Any] = {"roc_auc": {}, "at_threshold": {}}
    for name, values in scores.items():
        ones = np.ones((1, weights.shape[1]), dtype=np.int64)
        point = m.roc_auc_samples(values, test.duplicate, test.group, ones)[0]
        samples = m.roc_auc_samples(values, test.duplicate, test.group, weights)
        result["roc_auc"][name] = with_interval(point, samples)
        thresholds = sorted({*REPORTED, chosen[name]})
        result["at_threshold"][name] = [at_threshold(values, test, weights, t) for t in thresholds]

    # Paired: both systems are scored on the same resamples.
    result["guard_effect"] = []
    for t in REPORTED:
        off, on = (
            m.group_counts(scores[name] >= t, test.duplicate, test.group)
            for name in ("minilm", "minilm+guards")
        )
        row: dict[str, Any] = {"threshold": t}
        for name, rate in (("recall", m.recall), ("false_hit_rate", m.false_hit_rate)):
            row[f"{name}_change"] = with_interval(
                rate(on.sum(axis=0)) - rate(off.sum(axis=0)),
                rate(weights @ on) - rate(weights @ off),
            )
        result["guard_effect"].append(row)
    return result


def probe_edits(
    embedder: Embedder, texts: list[str], threshold: float
) -> tuple[dict[str, Any], FloatArray, BoolArray]:
    report, all_scores, all_vetoed = {}, [], []
    for name, edit in EDITS.items():
        pairs = edited_pairs(texts, edit)
        scores = similarity(embedder, [a for a, _ in pairs], [b for _, b in pairs])
        vetoed = np.array([conflicts(b, a) is not None for a, b in pairs])
        report[name] = {
            "pairs": len(pairs),
            "median_similarity": float(np.median(scores)),
            "served_without_guards": float((scores >= threshold).mean()),
            "served_with_guards": float(((scores >= threshold) & ~vetoed).mean()),
        }
        all_scores.append(scores)
        all_vetoed.append(vetoed)
    return report, np.concatenate(all_scores), np.concatenate(all_vetoed)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=Path("data/raw/mqp/mqp.csv"))
    parser.add_argument("--out", type=Path, default=Path("reports/cache"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    pairs = load_pairs(args.data)
    in_tuning = split_by_group(pairs.group, tuning_fraction=0.5, seed=SEED)
    test = pairs.subset(~in_tuning)
    # A few question_2 texts are reused under another question_1; keep those out of tuning too.
    reused = np.isin(pairs.query, test.query)
    tuning = pairs.subset(in_tuning & ~reused)

    minilm, hashing = MiniLMEmbedder(threads=2), HashEmbedder()
    scores: list[dict[str, FloatArray]] = []
    for split in (tuning, test):
        plain = similarity(minilm, split.cached, split.query)
        scores.append(
            {
                "minilm": plain,
                "minilm+guards": np.where(allowed(split), plain, VETOED),
                "hash": similarity(hashing, split.cached, split.query),
            }
        )
    on_tuning, on_test = scores

    choice = choose_on_tuning(tuning, on_tuning)
    chosen = {
        name: rates[str(ASSUMED_DUPLICATE_RATE)] for name, rates in choice["threshold"].items()
    }
    threshold = chosen["minilm+guards"]
    test_report = report_on_test(test, on_test, chosen)
    edits, edit_scores, edit_vetoed = probe_edits(minilm, sorted(set(test.cached)), threshold)

    example_scores = similarity(minilm, [a for a, _ in EXAMPLES], [b for _, b in EXAMPLES])
    calls = list(zip(test.query, test.cached, strict=True))
    seconds = min(timeit.repeat(lambda: [conflicts(q, c) for q, c in calls], number=1, repeat=5))

    report = {
        "dataset": {
            "pairs": len(pairs),
            "source_questions": len(np.unique(pairs.group)),
            "tuning_pairs": len(tuning),
            "test_pairs": len(test),
            "dropped_from_tuning": int((in_tuning & reused).sum()),
        },
        "settings": {
            "seed": SEED,
            "resamples": RESAMPLES,
            "max_false_hit_rate": MAX_FALSE_HIT_RATE,
            "assumed_duplicate_rate": ASSUMED_DUPLICATE_RATE,
            "embedder": minilm.version,
            "config_default_threshold": CacheConfig().similarity_threshold,
        },
        "chosen_threshold": threshold,
        "tuning": choice,
        "test": test_report,
        "edited_questions": edits,
        "invented_examples": [
            {"cached": a, "query": b, "similarity": float(s), "guard": conflicts(b, a)}
            for (a, b), s in zip(EXAMPLES, example_scores, strict=True)
        ],
        "guard_microseconds_per_call": seconds / len(calls) * 1e6,
    }
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    def share_served(values: FloatArray) -> FloatArray:
        return np.array([(values >= t).mean() for t in GRID])

    panels = {
        title: {
            "True duplicates": share_served(on_test[name][test.duplicate]),
            "Similar questions, different answer": share_served(on_test[name][~test.duplicate]),
            "Edited questions (generated)": share_served(edited),
        }
        for title, name, edited in (
            ("Similarity only", "minilm", edit_scores),
            ("With guards", "minilm+guards", np.where(edit_vetoed, VETOED, edit_scores)),
        )
    }
    plots.served_by_threshold(args.out / "served_by_threshold.png", GRID, panels, threshold)

    curves = []
    for label, name in (("MiniLM embeddings", "minilm"), ("Word overlap (hash embedder)", "hash")):
        total = curve(on_test[name], test).sum(axis=1)
        curves.append((label, m.recall(total), m.false_hit_rate(total)))
    marks = {
        f"{t:.2f}": tuple(line[np.searchsorted(GRID, t)] for line in curves[0][1:])
        for t in (0.75, 0.80, 0.86, 0.92)
    }
    plots.trade_off(args.out / "trade_off.png", curves, marks)
    print(f"chosen threshold {threshold}; wrote {args.out}/")


if __name__ == "__main__":
    main()
