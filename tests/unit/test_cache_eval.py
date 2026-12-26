import math
from pathlib import Path

import numpy as np
import pytest

from llmgate.ml.cache_eval import metrics as m
from llmgate.ml.cache_eval.data import load_pairs, split_by_group
from llmgate.ml.cache_eval.edits import double_number, drop_negation, edited_pairs, swap_antonym

# Two source questions, three pairs each. Served: 2 of 4 duplicates and 1 of 2 non-duplicates.
GROUP = np.array([7, 7, 7, 9, 9, 9])
DUPLICATE = np.array([True, True, False, True, True, False])
SCORES = np.array([0.9, 0.8, 0.7, 0.4, 0.3, 0.1])
SERVED = SCORES >= 0.65


def test_group_counts() -> None:
    counts = m.group_counts(SERVED, DUPLICATE, GROUP)
    assert counts.tolist() == [[2, 1, 2, 1], [0, 0, 2, 1]]


def test_rates_by_hand() -> None:
    total = m.group_counts(SERVED, DUPLICATE, GROUP).sum(axis=0)
    assert m.hit_rate(total) == pytest.approx(3 / 6)
    assert m.recall(total) == pytest.approx(2 / 4)
    assert m.false_accept_rate(total) == pytest.approx(1 / 2)
    assert m.false_hit_rate(total) == pytest.approx(1 / 3)


def test_false_hit_rate_depends_on_the_assumed_duplicate_rate() -> None:
    total = np.array([80.0, 5.0, 100.0, 100.0])
    # Of 1000 lookups at a 10% duplicate rate: 80 true hits, 900 * 5% = 45 false ones.
    assert m.false_hit_rate(total, 0.1) == pytest.approx(45 / 125)
    assert m.false_hit_rate(total, 0.5) == pytest.approx(float(m.false_hit_rate(total)))


def test_false_hit_rate_is_undefined_when_nothing_is_served() -> None:
    assert math.isnan(m.false_hit_rate(np.array([0.0, 0.0, 5.0, 5.0])))
    assert math.isnan(m.false_hit_rate(np.array([0.0, 0.0, 5.0, 5.0]), 0.2))


@pytest.mark.parametrize(
    ("rates", "expected"),
    [
        ([0.3, 0.04, 0.02, 0.0], 0.6),
        # 0.6 is within the limit, but 0.7 above it is not, so 0.6 was luck.
        ([0.3, 0.04, 0.06, 0.0], 0.8),
        ([0.3, 0.2, 0.1, math.nan], 0.8),
        ([0.01, 0.0, 0.0, 0.0], 0.5),
        ([0.3, 0.2, 0.1, 0.06], None),
    ],
)
def test_choose_threshold(rates: list[float], expected: float | None) -> None:
    grid = np.array([0.5, 0.6, 0.7, 0.8])
    assert m.choose_threshold(grid, np.array(rates), limit=0.05) == expected


def test_zero_events_still_leave_an_upper_bound() -> None:
    assert m.zero_event_upper_bound(1) == pytest.approx(0.95)
    # The "rule of three": about 3 / n for large n.
    assert m.zero_event_upper_bound(1000) == pytest.approx(3 / 1000, rel=0.01)


def test_bootstrap_draws_whole_groups_and_is_seeded() -> None:
    weights = m.bootstrap_weights(groups=5, resamples=50, seed=1)
    assert weights.shape == (50, 5)
    assert (weights.sum(axis=1) == 5).all()
    assert (weights == m.bootstrap_weights(groups=5, resamples=50, seed=1)).all()


def test_interval_ignores_undefined_resamples() -> None:
    samples = np.append(np.linspace(0, 1, 1001), math.nan)
    assert m.interval(samples) == pytest.approx((0.025, 0.975))


def test_roc_auc_samples_weight_rows_by_group() -> None:
    # Unweighted: 6 of the 8 (duplicate, non-duplicate) pairs are ordered correctly.
    # Drawing only one of the two groups leaves its own 2 duplicates above its non-duplicate.
    weights = np.array([[1, 1], [2, 0], [0, 2]])
    samples = m.roc_auc_samples(SCORES, DUPLICATE, GROUP, weights)
    assert samples.tolist() == pytest.approx([6 / 8, 1.0, 1.0])


def test_split_never_divides_a_group() -> None:
    group = np.repeat(np.arange(100), 2)
    tuning = split_by_group(group, tuning_fraction=0.3, seed=3)
    assert len(set(group[tuning])) == 30
    assert not set(group[tuning]) & set(group[~tuning])
    assert (tuning == split_by_group(group, tuning_fraction=0.3, seed=3)).all()


def test_load_pairs(tmp_path: Path) -> None:
    path = tmp_path / "pairs.csv"
    path.write_text('1,"a, b",c,1\n1,"a, b",d,0\n2,e,f,1\n', encoding="utf-8")
    pairs = load_pairs(path)
    assert pairs.cached == ["a, b", "a, b", "e"]
    assert pairs.query == ["c", "d", "f"]
    assert pairs.duplicate.tolist() == [True, False, True]
    assert pairs.group.tolist() == [0, 0, 1]
    assert pairs.subset(~pairs.duplicate).query == ["d"]


@pytest.mark.parametrize(
    ("edit", "before", "after"),
    [
        (double_number, "Is 5 mg or 6 mg safe?", "Is 10 mg or 6 mg safe?"),
        (drop_negation, "Why can't I run?", "Why can I run?"),
        (drop_negation, "It won’t start, is it not on?", "It will start, is it not on?"),
        (drop_negation, "Is it not safe?", "Is it safe?"),
        (swap_antonym, "Before or after lunch?", "after or after lunch?"),
    ],
)
def test_edits(edit, before: str, after: str) -> None:
    assert edit(before) == after


def test_edited_pairs_skips_texts_the_edit_does_not_touch() -> None:
    assert edited_pairs(["no digits, isn’t it", "7 up"], double_number) == [("7 up", "14 up")]
    assert edited_pairs(["it’s fine"], drop_negation) == []
