"""Selection, fitting and the hold-out checks, on a small synthetic problem."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from llmgate.config import ModelConfig
from llmgate.ml.router import holdout, train
from llmgate.ml.router.candidates import FEATURE_NAMES, handcrafted
from llmgate.ml.router.dataset import GSM8K, RoutingData, assign_splits
from llmgate.ml.router.evaluate import quality_curve
from llmgate.ml.router.train import TARGET_GAP, Experiment, compare_candidates, fit_router
from llmgate.routing.model import RouterModel
from llmgate.types import Tier

N = 1500


@pytest.fixture(scope="module")
def experiment() -> Experiment:
    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(N, 6))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    chance = 1 / (1 + np.exp(-(4 * vectors[:, 0] - 1)))
    strong = rng.random(N) < 0.85
    weak = strong & (rng.random(N) > chance)
    domain = np.array([GSM8K, "law", "art", "chemistry"])[rng.integers(0, 4, N)]
    group = np.arange(N)
    data = RoutingData(
        prompts=[f"question {i}" for i in range(N)],
        domain=domain,
        weak_correct=weak,
        strong_correct=strong,
        group=group,
        split=assign_splits(group, domain, seed=0),
        answer_chars=(400.0, 800.0),
    )
    return Experiment(data, vectors.astype(np.float32).astype(np.float64), seed=0)


def fit(experiment: Experiment) -> tuple[RouterModel, dict[str, Any]]:
    data = experiment.data
    return fit_router(experiment, data.rows("train"), data.rows("validation"), alpha=1.0)


def test_exported_scores_equal_scikit_learns(experiment: Experiment, tmp_path: Path) -> None:
    data, x = experiment.data, experiment.embeddings
    rows, held_out, labels = data.rows("train"), data.rows("validation"), data.needs_strong
    base = LogisticRegression(alpha=1.0, max_iter=5000).fit(x[rows], labels[rows])
    platt = LogisticRegression(alpha=0.0).fit(
        base.decision_function(x[held_out]).reshape(-1, 1), labels[held_out]
    )
    expected = platt.predict_proba(base.decision_function(x).reshape(-1, 1))[:, 1]

    fit(experiment)[0].save(tmp_path, provenance={})
    actual = RouterModel.load(tmp_path).score(data.prompts, x.astype(np.float32))
    np.testing.assert_allclose(actual, expected, atol=1e-6)


def test_default_threshold_is_the_cheapest_that_reaches_the_target(experiment: Experiment) -> None:
    model, report = fit(experiment)
    rows = experiment.data.rows("validation")
    scores, outcomes = experiment.score(model, rows), experiment.outcomes(rows)
    curve = quality_curve(scores, outcomes)
    target = curve[0] + TARGET_GAP * (curve[-1] - curve[0])
    calls = int((scores >= model.default_threshold).sum())
    assert curve[calls] >= target > curve[:calls].max()
    assert report["strong_share"] == calls / len(rows)
    assert model.reference_size == len(rows)
    counts = np.array(model.reference_histogram) * len(rows)
    np.testing.assert_allclose(counts, np.histogram(scores, 50, (0, 1))[0], atol=1e-6)


def test_nothing_in_the_model_depends_on_the_test_split(experiment: Experiment) -> None:
    test = experiment.data.split == "test"
    flipped = replace(
        experiment.data,
        weak_correct=experiment.data.weak_correct ^ test,
        strong_correct=experiment.data.strong_correct ^ test,
    )
    vectors = np.where(test[:, None], 0.0, experiment.embeddings)
    other = Experiment(flipped, vectors, experiment.seed)
    assert vars(fit(experiment)[0])["version"] == fit(other)[0].version
    assert fit(experiment)[1] == fit(other)[1]


def test_selection_takes_the_simplest_that_is_not_measurably_worse(
    experiment: Experiment, monkeypatch: pytest.MonkeyPatch
) -> None:
    signal = experiment.embeddings[:, 0]
    noise = np.random.default_rng(2).normal(size=N)
    candidates = {
        "useless": (lambda inputs, rows, setting: noise, (1.0,)),
        "good": (lambda inputs, rows, setting: signal + setting * noise, (9.0, 0.01)),
        "a hair better, dearer": (lambda inputs, rows, setting: signal, (1.0,)),
    }
    monkeypatch.setattr(train, "CANDIDATES", candidates)
    report, chosen, setting = compare_candidates(experiment)
    assert (chosen, setting) == ("good", 0.01)
    assert report["useless"]["behind_best"]["ci95"][0] > 0


def test_unseen_subjects_are_scored_by_models_that_never_saw_them(
    experiment: Experiment, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = experiment.data
    model = fit(experiment)[0]
    scored: list[tuple[set[str], set[str]]] = []

    class Recorder:
        def __init__(self, seen: set[str]) -> None:
            self.seen = seen

        def score(self, texts: list[str], embeddings: Any) -> Any:
            scored.append((self.seen, {data.domain[int(t.split()[1])] for t in texts}))
            return model.score(texts, embeddings)

    def record(_: Experiment, rows: Any, validation: Any, alpha: float) -> tuple[Any, None]:
        return Recorder(set(data.domain[np.concatenate([rows, validation])])), None

    monkeypatch.setattr(holdout, "fit_router", record)
    rows = data.rows("test")
    rows = rows[data.domain[rows] != GSM8K]
    holdout.unseen_subjects(experiment, rows, experiment.score(model, rows), alpha=1.0, folds=3)
    assert set().union(*(held_out for _, held_out in scored)) == {"law", "art", "chemistry"}
    assert all(not seen & held_out for seen, held_out in scored)


def test_cost_uses_both_prices_and_the_assumed_lengths(experiment: Experiment) -> None:
    def price(tier: Tier, input_price: float, output_price: float) -> ModelConfig:
        return ModelConfig(
            provider="p",
            upstream_model="m",
            tier=tier,
            input_usd_per_mtok=input_price,
            output_usd_per_mtok=output_price,
        )

    data = replace(experiment.data, prompts=["x" * 40] * N)
    prices = (price(Tier.WEAK, 1.0, 2.0), price(Tier.STRONG, 10.0, 20.0))
    rows = np.arange(4)
    report = holdout.cost_report(data, rows, np.array([True, False, False, False]), prices)
    # Prompts are 10 tokens; answers 100 tokens (weak) and 200 (strong). US$ per 1,000 questions.
    weak, strong = (10 * 1 + 100 * 2) / 1000, (10 * 10 + 200 * 20) / 1000
    assert report["usd_per_1000_questions"] == pytest.approx(
        {"always_weak": weak, "router": (3 * weak + strong) / 4, "always_strong": strong}
    )


def test_answer_options_are_removed_whole() -> None:
    prompt = "Pick one.\nWhich is a fruit?\nA. Iron\nB. Apple\nC. Tin\nD. Lead\nAnswer:"
    assert holdout._OPTIONS.sub("", prompt) == "Pick one.\nWhich is a fruit?"


def test_handcrafted_features_of_a_known_text() -> None:
    row = dict(zip(FEATURE_NAMES, handcrafted(["Is 3 + 4 not 7?\nYES."])[0], strict=True))
    assert row["log_words"] == pytest.approx(np.log1p(7))
    assert row["numbers_per_word"] == pytest.approx(3 / 7)
    assert row["math_symbols_per_word"] == pytest.approx(1 / 7)
    assert row["log_lines"] == pytest.approx(np.log1p(1))
    assert row["has_negation"] == 1
    assert row["uppercase_share"] == pytest.approx(4 / 20)
    assert handcrafted([""]).shape == (1, len(FEATURE_NAMES))
