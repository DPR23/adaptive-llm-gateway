"""Routing policies: which tier should answer this request?"""

from __future__ import annotations

import logging

from llmgate.config import RoutingConfig
from llmgate.interfaces import DifficultyModel, Embedder, RoutingContext, RoutingPolicy
from llmgate.routing.experiment import HoldoutExperiment, hash_fraction
from llmgate.routing.model import RouterModel
from llmgate.types import RouteDecision, Tier

logger = logging.getLogger(__name__)


class AlwaysStrong:
    name = "always_strong"

    async def route(self, ctx: RoutingContext) -> RouteDecision:
        return RouteDecision(Tier.STRONG, self.name, reason="fixed tier")


class AlwaysWeak:
    name = "always_weak"

    async def route(self, ctx: RoutingContext) -> RouteDecision:
        return RouteDecision(Tier.WEAK, self.name, reason="fixed tier")


class RandomPolicy:
    """The control: a learned router must beat this at the same share of strong calls.

    Hashing the request id instead of drawing a number makes a replay repeat every decision.
    """

    name = "random"

    def __init__(self, strong_fraction: float, seed: str) -> None:
        self._strong_fraction = strong_fraction
        self._seed = seed

    async def route(self, ctx: RoutingContext) -> RouteDecision:
        strong = hash_fraction(self._seed, self.name, ctx.request_id) < self._strong_fraction
        return RouteDecision(Tier.STRONG if strong else Tier.WEAK, self.name, reason="random")


class LearnedPolicy:
    """Strong when the model thinks only the strong tier would answer correctly."""

    name = "learned"

    def __init__(self, model: DifficultyModel, embedder: Embedder, threshold: float) -> None:
        self._model = model
        self._embedder = embedder
        self._threshold = threshold

    async def route(self, ctx: RoutingContext) -> RouteDecision:
        stage = "embedder"
        try:
            embedding = ctx.embedding
            if embedding is None:
                embedding = (await self._embedder.embed([ctx.text]))[0]
            stage = "model"
            # Inline, not in a thread: one dot product takes about 4 us whatever the prompt length,
            # and handing it to a thread takes about 100 us.
            score = float(self._model.score([ctx.text], embedding.reshape(1, -1))[0])
            # Also catches NaN, which would otherwise compare as "below threshold" and go weak.
            if not 0.0 <= score <= 1.0:
                raise ValueError("score is not a probability")
        except Exception as exc:
            # Fail towards quality: a wrong strong call costs money, a wrong weak one an answer.
            # Only the type is logged, because an exception message may quote the prompt.
            error = type(exc).__name__
            logger.warning("router %s failed (%s); using strong", stage, error)
            return RouteDecision(
                Tier.STRONG,
                self.name,
                threshold=self._threshold,
                reason=f"fallback: {stage} failed ({error})",
            )
        strong = score >= self._threshold
        return RouteDecision(
            Tier.STRONG if strong else Tier.WEAK,
            self.name,
            score=score,
            threshold=self._threshold,
            reason="score at or above threshold" if strong else "score below threshold",
        )


def build_policy(
    cfg: RoutingConfig, embedder: Embedder, model: DifficultyModel | None = None
) -> RoutingPolicy:
    """Raises at startup on a missing or mismatched artifact; only request-time errors fall back."""
    policy: RoutingPolicy
    match cfg.policy:
        case "always_strong":
            policy = AlwaysStrong()
        case "always_weak":
            policy = AlwaysWeak()
        case "random":
            policy = RandomPolicy(cfg.random_strong_fraction, cfg.seed)
        case "learned":
            policy = _build_learned(cfg, embedder, model)
    if cfg.holdout_fraction > 0:
        policy = HoldoutExperiment(policy, holdout_fraction=cfg.holdout_fraction, seed=cfg.seed)
    return policy


def _build_learned(
    cfg: RoutingConfig, embedder: Embedder, model: DifficultyModel | None
) -> LearnedPolicy:
    if model is None:
        model = RouterModel.load(cfg.artifact)
    threshold = cfg.threshold
    if isinstance(model, RouterModel):
        if model.embedder_version != embedder.version:
            raise ValueError(
                f"router was trained on {model.embedder_version!r} embeddings, "
                f"but the gateway uses {embedder.version!r}"
            )
        if threshold is None:
            threshold = model.default_threshold
    if threshold is None:
        raise ValueError("routing.threshold must be set for a model without a default threshold")
    return LearnedPolicy(model, embedder, threshold)
