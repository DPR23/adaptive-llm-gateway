"""Holdout experiment: a random slice of traffic always gets the strong model.

Offline labels go stale, so the router is judged on live traffic by comparing the two arms.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, replace
from statistics import NormalDist

from llmgate.interfaces import RoutingContext, RoutingPolicy
from llmgate.types import RouteDecision, Tier

HOLDOUT = "holdout"


def hash_fraction(seed: str, purpose: str, key: str) -> float:
    """Uniform in [0, 1), the same in every process and replica for the same inputs.

    ``purpose`` keeps two uses of one key independent: without it, the holdout would be exactly
    the requests that the random policy sends to the strong tier first.
    """
    digest = hashlib.sha256(f"{seed}/{purpose}/{key}".encode()).digest()
    # 53 bits is what a float holds exactly; 64 could round up to 1.0.
    return (int.from_bytes(digest[:8], "big") >> 11) / 2**53


class HoldoutExperiment:
    """Runs a policy on most requests and overrides it with the strong tier on the holdout.

    The unit is the request, not the tenant. Outcomes are per answer, and tenants are few and
    unequal: a 5% holdout of ten tenants is usually empty or one customer paying for all of it.
    Assignment follows the request id, so a client that reuses one id stays in one arm.
    """

    def __init__(self, treatment: RoutingPolicy, *, holdout_fraction: float, seed: str) -> None:
        self.name = f"{treatment.name}+{HOLDOUT}"
        self._treatment = treatment
        self._fraction = holdout_fraction
        self._seed = seed

    def arm_for(self, key: str) -> str:
        in_holdout = hash_fraction(self._seed, HOLDOUT, key) < self._fraction
        return HOLDOUT if in_holdout else self._treatment.name

    async def route(self, ctx: RoutingContext) -> RouteDecision:
        # The holdout is scored too. Where the router would have chosen strong, both arms do the
        # same thing and only add noise; its score lets the analysis drop those requests.
        decision = await self._treatment.route(ctx)
        arm = self.arm_for(ctx.request_id)
        if arm != HOLDOUT:
            return replace(decision, arm=arm)
        return replace(
            decision,
            tier=Tier.STRONG,
            policy="always_strong",
            arm=arm,
            reason=f"holdout; {decision.policy} chose {decision.tier.value}: {decision.reason}",
        )


@dataclass(frozen=True, slots=True)
class ProportionDifference:
    estimate: float
    low: float
    high: float


@dataclass(frozen=True, slots=True)
class SampleSize:
    treatment: int
    holdout: int


def _wilson(successes: int, total: int, z: float) -> tuple[float, float]:
    p = successes / total
    centre = p + z * z / (2 * total)
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    scale = 1 + z * z / total
    return (centre - margin) / scale, (centre + margin) / scale


def difference_in_proportions(
    treatment_successes: int,
    treatment_total: int,
    holdout_successes: int,
    holdout_total: int,
    *,
    confidence: float = 0.95,
) -> ProportionDifference:
    """Treatment minus holdout, with Newcombe's hybrid score interval (1998, method 10).

    The usual Wald interval is too narrow when an arm is small or its rate is near 0 or 1, and
    a holdout is small on purpose.
    """
    for successes, total in (
        (treatment_successes, treatment_total),
        (holdout_successes, holdout_total),
    ):
        if not 0 <= successes <= total or total == 0:
            raise ValueError("each arm needs total > 0 and 0 <= successes <= total")
    z = NormalDist().inv_cdf((1 + confidence) / 2)
    p_t, p_h = treatment_successes / treatment_total, holdout_successes / holdout_total
    low_t, high_t = _wilson(treatment_successes, treatment_total, z)
    low_h, high_h = _wilson(holdout_successes, holdout_total, z)
    estimate = p_t - p_h
    return ProportionDifference(
        estimate=estimate,
        low=estimate - math.hypot(p_t - low_t, high_h - p_h),
        high=estimate + math.hypot(high_t - p_t, p_h - low_h),
    )


def required_sample_size(
    baseline: float,
    effect: float,
    *,
    holdout_fraction: float = 0.5,
    confidence: float = 0.95,
    power: float = 0.8,
) -> SampleSize:
    """Requests per arm to detect ``effect`` (treatment minus ``baseline``, the holdout's rate).

    Normal approximation for a two-sided test. Uneven arms cost more traffic in total: the
    smaller arm dominates the variance. Plan with a margin when the holdout is small: the score
    interval above is stricter there, and a planned 0.80 measured 0.75 with 457 held out.
    """
    treated = baseline + effect
    if effect == 0 or not (0 < baseline < 1 and 0 < treated < 1 and 0 < holdout_fraction < 1):
        raise ValueError("rates and holdout_fraction must be inside (0, 1) and effect non-zero")
    z = NormalDist().inv_cdf((1 + confidence) / 2) + NormalDist().inv_cdf(power)
    ratio = (1 - holdout_fraction) / holdout_fraction
    variance = treated * (1 - treated) / ratio + baseline * (1 - baseline)
    holdout = z * z * variance / (effect * effect)
    return SampleSize(treatment=math.ceil(holdout * ratio), holdout=math.ceil(holdout))
