import subprocess
import sys

import numpy as np
import pytest

from llmgate.interfaces import RoutingContext
from llmgate.routing.experiment import (
    HOLDOUT,
    HoldoutExperiment,
    difference_in_proportions,
    hash_fraction,
    required_sample_size,
)
from llmgate.routing.policies import RandomPolicy
from llmgate.types import RouteDecision, Tier

IDS = [f"req-{i}" for i in range(20_000)]


class WeakTreatment:
    name = "learned"

    async def route(self, ctx: RoutingContext) -> RouteDecision:
        return RouteDecision(Tier.WEAK, self.name, score=0.1, threshold=0.4, reason="low")


def experiment(fraction: float = 0.1, seed: str = "s") -> HoldoutExperiment:
    return HoldoutExperiment(WeakTreatment(), holdout_fraction=fraction, seed=seed)


def test_assignment_is_the_same_in_another_process() -> None:
    # Guards against builtin hash(), which is salted per process.
    code = "from llmgate.routing.experiment import hash_fraction as h; print(h('s', 'p', 'k'))"
    other = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert float(other.stdout) == hash_fraction("s", "p", "k")


def test_arms_are_balanced_and_depend_on_the_seed() -> None:
    arms = [experiment().arm_for(i) for i in IDS]
    assert arms == [experiment().arm_for(i) for i in IDS]
    # 4 standard errors of a 0.1 share over 20,000 requests.
    assert arms.count(HOLDOUT) / len(IDS) == pytest.approx(0.1, abs=0.0085)
    reseeded = [experiment(seed="s2").arm_for(i) for i in IDS]
    both = sum(a == b == HOLDOUT for a, b in zip(arms, reseeded, strict=True))
    # Independent salts overlap by chance only: 1% of 20,000, plus or minus 4 standard errors.
    assert both == pytest.approx(200, abs=57)


def test_hash_fractions_are_uniform() -> None:
    counts, _ = np.histogram([hash_fraction("s", "p", i) for i in IDS], bins=20, range=(0, 1))
    chi2 = float(((counts - 1000) ** 2 / 1000).sum())
    assert chi2 < 43.8  # 0.999 quantile of chi-square with 19 degrees of freedom


def test_raising_the_fraction_only_moves_requests_into_the_holdout() -> None:
    small = {i for i in IDS if experiment(0.05).arm_for(i) == HOLDOUT}
    large = {i for i in IDS if experiment(0.2).arm_for(i) == HOLDOUT}
    assert small < large


@pytest.mark.parametrize(("fraction", "expected"), [(0.0, 0), (1.0, len(IDS))])
def test_extreme_fractions_are_exact(fraction: float, expected: int) -> None:
    assert sum(experiment(fraction).arm_for(i) == HOLDOUT for i in IDS) == expected


async def test_holdout_goes_to_strong_and_keeps_the_score() -> None:
    policy = experiment(0.5)
    seen = {}
    for request_id in IDS[:50]:
        decision = await policy.route(RoutingContext(request_id, "t", "hello"))
        assert decision.arm == policy.arm_for(request_id)
        assert (decision.score, decision.threshold) == (0.1, 0.4)
        seen[decision.arm] = (decision.tier, decision.policy, decision.reason)
    assert seen == {
        "learned": (Tier.WEAK, "learned", "low"),
        HOLDOUT: (Tier.STRONG, "always_strong", "holdout; learned chose weak: low"),
    }


async def test_holdout_does_not_bias_the_random_policy() -> None:
    policy = HoldoutExperiment(RandomPolicy(0.5, "s"), holdout_fraction=0.2, seed="s")
    decisions = [await policy.route(RoutingContext(i, "t", "")) for i in IDS]
    treated = [d.tier for d in decisions if d.arm == "random"]
    # With one shared hash the holdout would eat strong picks and leave 0.375 here.
    assert treated.count(Tier.STRONG) / len(treated) == pytest.approx(0.5, abs=0.016)


@pytest.mark.parametrize(
    ("counts", "low", "high"),
    [
        # Expected values agree with statsmodels: confint_proportions_2indep(method="newcomb").
        ((56, 70, 48, 80), 0.0524, 0.3339),
        ((9, 10, 3, 10), 0.1705, 0.8090),
        ((6, 7, 2, 7), 0.0582, 0.8062),
        ((5, 56, 0, 29), -0.0381, 0.1926),
        ((10, 10, 0, 20), 0.6791, 1.0000),
    ],
)
def test_interval_matches_an_independent_implementation(
    counts: tuple[int, int, int, int], low: float, high: float
) -> None:
    result = difference_in_proportions(*counts)
    assert result.estimate == pytest.approx(counts[0] / counts[1] - counts[2] / counts[3])
    assert (result.low, result.high) == (
        pytest.approx(low, abs=5e-5),
        pytest.approx(high, abs=5e-5),
    )


@pytest.mark.parametrize("counts", [(1, 0, 0, 10), (5, 4, 0, 10), (-1, 4, 0, 10)])
def test_interval_rejects_impossible_counts(counts: tuple[int, int, int, int]) -> None:
    with pytest.raises(ValueError, match="each arm"):
        difference_in_proportions(*counts)


@pytest.mark.parametrize(
    ("p_t", "n_t", "p_h", "n_h"), [(0.83, 1900, 0.85, 100), (0.97, 950, 0.98, 50)]
)
def test_interval_covers_the_true_difference_95_percent_of_the_time(
    p_t: float, n_t: int, p_h: float, n_h: int
) -> None:
    rng = np.random.default_rng(7)
    runs = 10_000
    draws = zip(rng.binomial(n_t, p_t, runs), rng.binomial(n_h, p_h, runs), strict=True)
    intervals = [difference_in_proportions(int(t), n_t, int(h), n_h) for t, h in draws]
    coverage = sum(i.low <= p_t - p_h <= i.high for i in intervals) / runs
    print(f"coverage at {p_t}/{n_t} against {p_h}/{n_h}: {coverage:.4f}")
    assert 0.94 <= coverage <= 0.975


def test_sample_size_matches_a_hand_computed_example() -> None:
    # (1.959964 + 0.841621)^2 * (0.65 * 0.35 + 0.85 * 0.15) / 0.2^2 = 69.7
    size = required_sample_size(0.85, -0.2)
    assert (size.treatment, size.holdout) == (70, 70)
    # 7.848879 * (0.65 * 0.35 / 9 + 0.85 * 0.15) / 0.2^2 = 29.98, times 9 = 269.8
    uneven = required_sample_size(0.85, -0.2, holdout_fraction=0.1)
    assert (uneven.treatment, uneven.holdout) == (270, 30)


@pytest.mark.parametrize(
    ("effect", "holdout", "power"),
    # The shortfall in the second row is real: the score interval is asymmetric in small arms.
    [(-0.02, 2810, 0.78), (-0.05, 457, 0.75)],
)
def test_sample_size_delivers_roughly_the_planned_power(
    effect: float, holdout: int, power: float
) -> None:
    size = required_sample_size(0.85, effect, holdout_fraction=0.1)
    assert size.holdout == holdout
    rng = np.random.default_rng(8)
    runs = 5_000
    draws = zip(
        rng.binomial(size.treatment, 0.85 + effect, runs),
        rng.binomial(size.holdout, 0.85, runs),
        strict=True,
    )
    detected = sum(
        difference_in_proportions(int(t), size.treatment, int(h), size.holdout).high < 0
        for t, h in draws
    )
    print(f"power at {size}: {detected / runs:.4f}")
    assert detected / runs == pytest.approx(power, abs=0.025)


@pytest.mark.parametrize(("baseline", "effect"), [(0.8, 0.0), (0.9, 0.1), (0.0, 0.1)])
def test_sample_size_rejects_impossible_inputs(baseline: float, effect: float) -> None:
    with pytest.raises(ValueError, match="inside"):
        required_sample_size(baseline, effect)
