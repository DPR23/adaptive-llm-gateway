"""Everything read from the test split, after every choice has been made elsewhere."""

from __future__ import annotations

import re
import time
from pathlib import Path

import numpy as np

from llmgate.config import ModelConfig
from llmgate.ml.router.dataset import GSM8K, SPLITS, Bools, RoutingData, assign_splits
from llmgate.ml.router.evaluate import (
    Floats,
    Ints,
    Outcomes,
    area_gain,
    at_share,
    auc,
    bootstrap,
    calibration_bins,
    calibration_error,
    gap_recovered,
    oracle_scores,
    quality_curve,
    random_curve,
    with_interval,
    within_subject_auc,
)
from llmgate.ml.router.train import Experiment, Json, cached_embeddings, fit_router
from llmgate.routing.model import RouterModel

CHARS_PER_TOKEN = 4
# (weak model, strong model)
Prices = tuple[ModelConfig, ModelConfig]

_OPTIONS = re.compile(r"\nA\. .*\Z", re.DOTALL)

# Easy requests that any small model handles. Written before looking at a single score.
EVERYDAY_PROMPTS = (
    "What is the capital of France?",
    "Hi, how are you?",
    "Thanks, that helps!",
    "What is 2 + 2?",
    "What day comes after Monday?",
    "Translate 'good morning' into Spanish.",
    "Write a short birthday message for my sister.",
    "Give me three ideas for dinner tonight.",
    "How do I reverse a list in Python?",
    "Fix the grammar: she go to school every day.",
)


def routing_report(scores: Floats, outcomes: Outcomes, threshold: float, *, seed: int) -> Json:
    """How well the scores rank questions, then what one threshold buys."""
    strong = scores >= threshold

    def accuracy(r: Ints) -> float:
        return float(np.where(strong[r], outcomes.strong[r], outcomes.weak[r]).mean())

    def gain_over_random(r: Ints) -> float:
        weak, best = outcomes.weak[r].mean(), outcomes.strong[r].mean()
        return float(accuracy(r) - (weak + strong[r].mean() * (best - weak)))

    def gap(r: Ints) -> float:
        weak, best = outcomes.weak[r].mean(), outcomes.strong[r].mean()
        return float((accuracy(r) - weak) / (best - weak))

    statistics = {
        "auc": lambda r: auc(scores[r], outcomes.take(r)),
        "area_gain": lambda r: area_gain(scores[r], outcomes.take(r)),
        "accuracy": accuracy,
        "gain_over_random": gain_over_random,
        "gap_recovered": gap,
    }
    return {
        "questions": len(scores),
        "label_rate": float(outcomes.needs_strong.mean()),
        "mean_score": float(scores.mean()),
        "always_weak": float(outcomes.weak.mean()),
        "always_strong": float(outcomes.strong.mean()),
        "strong_share": float(strong.mean()),
        **{name: with_interval(f, outcomes.group, seed=seed) for name, f in statistics.items()},
    }


def evaluate_on_test(
    experiment: Experiment, model: RouterModel, alpha: float, prices: Prices, cache: Path
) -> Json:
    data, rows, seed = experiment.data, experiment.data.rows("test"), experiment.seed
    scores, outcomes = experiment.score(model, rows), experiment.outcomes(rows)
    domain, threshold = data.domain[rows], model.default_threshold
    mmlu = domain != GSM8K
    subsets = {
        "all": np.full(len(rows), True),
        "mmlu": mmlu,
        "gsm8k": ~mmlu,
        "all_without_moral_scenarios": domain != "moral_scenarios",
    }
    return {
        "subsets": {
            name: routing_report(
                scores[keep], outcomes.take(np.flatnonzero(keep)), threshold, seed=seed
            )
            for name, keep in subsets.items()
        },
        "gap_recovered_at_share": {
            str(share): with_interval(
                lambda r, share=share: gap_recovered(scores[r], outcomes.take(r), share),  # type: ignore[misc]
                outcomes.group,
                seed=seed,
            )
            for share in (0.2, 0.4, 0.5, 0.6, 0.8)
        },
        "calibration_error": calibration_error(scores, outcomes.needs_strong),
        "calibration_bins": [vars(b) for b in calibration_bins(scores, outcomes.needs_strong)],
        "cost": cost_report(data, rows, scores >= threshold, prices),
        "topic_only": topic_only(experiment, rows, scores),
        "unseen_subjects": unseen_subjects(experiment, rows[mmlu], scores[mmlu], alpha),
        "mmlu_to_gsm8k": mmlu_to_gsm8k(experiment, alpha),
        "without_answer_options": without_options(experiment, model, rows[mmlu], cache),
        "everyday_prompts": everyday_prompts(model, cache),
        "other_splits": other_splits(experiment, alpha),
    }


def other_splits(experiment: Experiment, alpha: float, count: int = 10) -> list[Json]:
    """Train and test again on other random splits: was the reported one lucky?

    The bootstrap interval cannot say, because it keeps the training data and the split fixed.
    """
    data = experiment.data
    results: list[Json] = []
    for seed in range(experiment.seed + 1, experiment.seed + 1 + count):
        split = assign_splits(data.group, data.domain, seed=seed)
        train, validation, test = (np.flatnonzero(split == name) for name in SPLITS)
        model, _ = fit_router(experiment, train, validation, alpha)
        scores, outcomes = experiment.score(model, test), experiment.outcomes(test)
        strong = scores >= model.default_threshold
        weak, best = outcomes.weak.mean(), outcomes.strong.mean()
        accuracy = np.where(strong, outcomes.strong, outcomes.weak).mean()
        results.append(
            {
                "seed": seed,
                "auc": auc(scores, outcomes),
                "strong_share": float(strong.mean()),
                "gain_over_random": float(accuracy - (weak + strong.mean() * (best - weak))),
                "gap_recovered": float((accuracy - weak) / (best - weak)),
            }
        )
    return results


# --- how much of it is topic recognition --------------------------------------------------------


def topic_only(experiment: Experiment, rows: Ints, scores: Floats) -> Json:
    """Against a reference that knows each question's subject and nothing else about it."""
    data, train = experiment.data, experiment.data.rows("train")
    outcomes, domain = experiment.outcomes(rows), data.domain[rows]
    rate = {name: data.needs_strong[train][data.domain[train] == name].mean() for name in domain}
    prior = np.array([rate[name] for name in domain])
    return {
        "subject_average_auc": auc(prior, outcomes),
        "subject_average_area_gain": area_gain(prior, outcomes),
        "router_minus_subject_average": with_interval(
            lambda r: (
                area_gain(scores[r], outcomes.take(r)) - area_gain(prior[r], outcomes.take(r))
            ),
            outcomes.group,
            seed=experiment.seed,
        ),
        "router_auc_within_subject": with_interval(
            lambda r: within_subject_auc(scores[r], outcomes.take(r), domain[r]),
            outcomes.group,
            seed=experiment.seed,
        ),
    }


# --- how it behaves away from its training distribution -----------------------------------------


def unseen_subjects(
    experiment: Experiment, rows: Ints, seen_scores: Floats, alpha: float, folds: int = 5
) -> Json:
    """The same MMLU test questions, scored by models that never saw their subject."""
    data, outcomes = experiment.data, experiment.outcomes(rows)
    subjects = np.unique(data.domain[rows])
    np.random.default_rng(experiment.seed).shuffle(subjects)
    scores = np.empty(len(rows))
    for held_out in np.array_split(subjects, folds):
        model = _fit_where(experiment, ~np.isin(data.domain, held_out), alpha)
        here = np.isin(data.domain[rows], held_out)
        scores[here] = experiment.score(model, rows[here])
    statistics = {
        "auc": lambda r: auc(scores[r], outcomes.take(r)),
        "area_gain": lambda r: area_gain(scores[r], outcomes.take(r)),
        "area_gain_lost": lambda r: (
            area_gain(seen_scores[r], outcomes.take(r)) - area_gain(scores[r], outcomes.take(r))
        ),
    }
    return {
        name: with_interval(f, outcomes.group, seed=experiment.seed)
        for name, f in statistics.items()
    }


def mmlu_to_gsm8k(experiment: Experiment, alpha: float) -> Json:
    """All of GSM8K is unseen by a model trained, calibrated and thresholded on MMLU alone."""
    model = _fit_where(experiment, ~experiment.data.is_gsm8k, alpha)
    rows = np.flatnonzero(experiment.data.is_gsm8k)
    return routing_report(
        experiment.score(model, rows),
        experiment.outcomes(rows),
        model.default_threshold,
        seed=experiment.seed,
    )


def without_options(experiment: Experiment, model: RouterModel, rows: Ints, cache: Path) -> Json:
    """Chat users do not append "A. ... B. ... Answer:". Remove that and score again."""
    stems = [_OPTIONS.sub("", experiment.data.prompts[i]) for i in rows]
    scores = model.score(stems, cached_embeddings(stems, cache).astype(np.float32))
    return routing_report(
        scores, experiment.outcomes(rows), model.default_threshold, seed=experiment.seed
    )


def everyday_prompts(model: RouterModel, cache: Path) -> Json:
    """Where easy chat requests land. No labels, so this shows behaviour, not accuracy."""
    scores = model.score(
        EVERYDAY_PROMPTS, cached_embeddings(EVERYDAY_PROMPTS, cache).astype(np.float32)
    )
    return {
        "sent_to_strong": int((scores >= model.default_threshold).sum()),
        "scores": dict(zip(EVERYDAY_PROMPTS, scores.tolist(), strict=True)),
    }


def _fit_where(experiment: Experiment, allowed: Bools, alpha: float) -> RouterModel:
    split = experiment.data.split
    train, validation = (np.flatnonzero(allowed & (split == s)) for s in ("train", "validation"))
    return fit_router(experiment, train, validation, alpha)[0]


# --- money and time -----------------------------------------------------------------------------


def question_costs(data: RoutingData, rows: Ints, prices: Prices) -> tuple[Floats, Floats]:
    """Approximate US dollars per question on each model.

    Tokens are characters / 4. Every answer gets that model's mean GSM8K answer length, because the
    MMLU files record only whether the answer was right.
    """
    prompt = np.array([len(data.prompts[i]) for i in rows]) / CHARS_PER_TOKEN
    weak, strong = (
        (prompt * price.input_usd_per_mtok + chars / CHARS_PER_TOKEN * price.output_usd_per_mtok)
        / 1e6
        for price, chars in zip(prices, data.answer_chars, strict=True)
    )
    return weak, strong


def cost_report(data: RoutingData, rows: Ints, to_strong: Bools, prices: Prices) -> Json:
    weak, strong = question_costs(data, rows, prices)
    per_thousand = {
        "always_weak": float(weak.mean() * 1000),
        "router": float(np.where(to_strong, strong, weak).mean() * 1000),
        "always_strong": float(strong.mean() * 1000),
    }
    return {
        "usd_per_1000_questions": per_thousand,
        "router_as_share_of_always_strong": per_thousand["router"] / per_thousand["always_strong"],
        "answer_tokens_assumed": [chars / CHARS_PER_TOKEN for chars in data.answer_chars],
    }


def cost_quality_series(
    experiment: Experiment, model: RouterModel, prices: Prices
) -> dict[str, Floats]:
    """Series for the cost-quality figure, one point per percent of strong calls."""
    rows = experiment.data.rows("test")
    scores, outcomes = experiment.score(model, rows), experiment.outcomes(rows)
    weak_cost, strong_cost = question_costs(experiment.data, rows, prices)
    shares = np.linspace(0, 1, 101)

    def sample(curve: Floats) -> Floats:
        return np.array([at_share(curve, share) for share in shares])

    def gain(r: Ints) -> Floats:
        taken = outcomes.take(r)
        return sample(quality_curve(scores[r], taken) - random_curve(taken))

    def cost(s: Floats) -> Floats:
        extra = (strong_cost - weak_cost)[np.argsort(-s, kind="stable")]
        total = weak_cost.sum() + np.concatenate([[0.0], np.cumsum(extra)])
        return sample(total / len(rows) * 1000)

    oracle = oracle_scores(outcomes)
    low, high = bootstrap(gain, outcomes.group, seed=experiment.seed)
    return {
        "share": shares,
        "router": sample(quality_curve(scores, outcomes)),
        "random": sample(random_curve(outcomes)),
        "oracle": sample(quality_curve(oracle, outcomes)),
        "router_cost": cost(scores),
        "random_cost": weak_cost.mean() * 1000 + shares * (strong_cost - weak_cost).mean() * 1000,
        "oracle_cost": cost(oracle),
        "gain": gain(np.arange(len(rows))),
        "gain_low": low,
        "gain_high": high,
    }


def scoring_latency(model: RouterModel, embedding: Floats, calls: int = 20_000) -> Json:
    """One text per call with its embedding ready: what routing adds to a request."""
    row = embedding.astype(np.float32).reshape(1, -1)
    elapsed = np.empty(calls)
    for i in range(calls):
        start = time.perf_counter()
        model.score([""], row)
        elapsed[i] = time.perf_counter() - start
    p50, p99 = np.percentile(elapsed * 1e6, [50, 99])
    return {"p50_us": float(p50), "p99_us": float(p99), "calls": calls}
