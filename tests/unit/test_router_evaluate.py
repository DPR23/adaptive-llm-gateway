"""Routing metrics, checked against cases small enough to work out by hand."""

from __future__ import annotations

import numpy as np
import pytest

from llmgate.ml.router.evaluate import (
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


def outcomes(weak: list[int], strong: list[int], group: list[int] | None = None) -> Outcomes:
    return Outcomes(
        np.array(weak, dtype=bool),
        np.array(strong, dtype=bool),
        np.array(group or range(len(weak))),
    )


# Strong helps on the first, hurts on the second, changes nothing on the others.
FOUR = outcomes(weak=[0, 1, 1, 0], strong=[1, 0, 1, 0])


def test_quality_curve_follows_the_ranking() -> None:
    assert quality_curve(np.array([4.0, 1, 3, 2]), FOUR) == pytest.approx(
        [0.5, 0.75, 0.75, 0.75, 0.5]
    )
    assert quality_curve(np.array([1.0, 4, 3, 2]), FOUR) == pytest.approx(
        [0.5, 0.25, 0.25, 0.25, 0.5]
    )


def test_curve_ends_are_always_weak_and_always_strong() -> None:
    o = outcomes(weak=[0, 0, 1, 0], strong=[1, 1, 1, 0])
    curve = quality_curve(np.array([0.1, 0.9, 0.5, 0.3]), o)
    assert (curve[0], curve[-1]) == (o.weak.mean(), o.strong.mean())
    assert random_curve(o) == pytest.approx([0.25, 0.375, 0.5, 0.625, 0.75])


def test_constant_scores_are_worth_exactly_random_routing() -> None:
    o = outcomes(weak=[0, 1, 0, 0, 1], strong=[1, 1, 1, 0, 0])
    assert quality_curve(np.zeros(5), o) == pytest.approx(random_curve(o))
    assert area_gain(np.zeros(5), o) == pytest.approx(0)


def test_no_ranking_beats_the_oracle() -> None:
    rng = np.random.default_rng(0)
    o = Outcomes(rng.random(200) < 0.6, rng.random(200) < 0.8, np.arange(200))
    best = quality_curve(oracle_scores(o), o)
    for _ in range(20):
        assert (quality_curve(rng.random(200), o) <= best + 1e-12).all()


def test_gap_recovered_and_at_share() -> None:
    o = outcomes(weak=[0, 0, 1, 0], strong=[1, 1, 1, 0])
    scores = np.array([4.0, 3, 2, 1])
    assert gap_recovered(scores, o, 0.25) == pytest.approx(0.5)
    assert gap_recovered(scores, o, 0.5) == pytest.approx(1)
    assert at_share(np.array([0.0, 1, 2, 3, 4]), 0.75) == 3


def test_auc_scores_the_label_not_the_strong_models_accuracy() -> None:
    # Row 2 is right on both models: strong is right, but it is not worth the money.
    o = outcomes(weak=[0, 0, 1], strong=[1, 0, 1])
    assert auc(np.array([0.9, 0.1, 0.2]), o) == 1
    assert auc(np.array([0.2, 0.1, 0.9]), o) == 0.5


def test_knowing_only_the_subject_gives_a_within_subject_auc_of_one_half() -> None:
    rng = np.random.default_rng(0)
    subject = np.array(["easy"] * 200 + ["hard"] * 200)
    rate = np.where(subject == "hard", 0.7, 0.1)
    o = Outcomes(np.zeros(400, dtype=bool), rng.random(400) < rate, np.arange(400))
    assert auc(rate, o) > 0.7
    assert within_subject_auc(rate, o, subject) == pytest.approx(0.5)


def test_calibration_error() -> None:
    labels = np.array([True, False] * 50 + [True] * 100)
    scores = np.array([0.5] * 100 + [1.0] * 100)
    assert calibration_error(scores, labels, bins=2) == pytest.approx(0)
    assert calibration_error(scores - 0.2, labels, bins=2) == pytest.approx(0.2)
    assert [b.count for b in calibration_bins(scores, labels, bins=4)] == [50] * 4


def test_bootstrap_resamples_whole_groups_and_repeats_with_its_seed() -> None:
    group = np.repeat(np.arange(30), 3)
    drawn: list[np.ndarray] = []

    def record(rows: np.ndarray) -> float:
        drawn.append(np.bincount(rows, minlength=90).reshape(30, 3))
        return float(rows.mean())

    first = bootstrap(record, group, seed=5, draws=20)
    assert all((copies == copies[:, :1]).all() and copies[:, 0].sum() == 30 for copies in drawn)
    assert first == bootstrap(record, group, seed=5, draws=20)


def test_interval_covers_the_value_and_is_wider_for_grouped_data() -> None:
    rng = np.random.default_rng(1)
    values = np.repeat(rng.normal(size=40), 5)
    mean = lambda rows: float(values[rows].mean())  # noqa: E731
    grouped = with_interval(mean, np.repeat(np.arange(40), 5), seed=0)
    independent = with_interval(mean, np.arange(200), seed=0)
    low, high = grouped["ci95"]
    assert low < grouped["value"] < high
    assert high - low > 1.5 * (independent["ci95"][1] - independent["ci95"][0])
