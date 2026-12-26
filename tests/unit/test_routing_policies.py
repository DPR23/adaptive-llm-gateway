import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from llmgate.config import RoutingConfig
from llmgate.embeddings.hashing import HashEmbedder
from llmgate.interfaces import RoutingContext, Vector
from llmgate.routing import build_policy
from llmgate.routing.experiment import HoldoutExperiment
from llmgate.routing.model import RouterModel
from llmgate.routing.policies import LearnedPolicy, RandomPolicy
from llmgate.types import Tier

SECRET = "my password is hunter2"


class FakeModel:
    version = "fake"

    def __init__(self, score: float = 0.5, error: Exception | None = None) -> None:
        self.result = score
        self.error = error
        self.calls: list[tuple[list[str], tuple[int, ...]]] = []

    def score(self, texts: Sequence[str], embeddings: Vector) -> np.ndarray[Any, Any]:
        self.calls.append((list(texts), embeddings.shape))
        if self.error:
            raise self.error
        return np.array([self.result])


class SpyEmbedder(HashEmbedder):
    def __init__(self, error: Exception | None = None) -> None:
        super().__init__(dim=8)
        self.error = error
        self.calls = 0

    async def embed(self, texts: Sequence[str]) -> Vector:
        self.calls += 1
        if self.error:
            raise self.error
        return await super().embed(texts)


def ctx(request_id: str = "r1", text: str = SECRET, embedding: Vector | None = None) -> Any:
    return RoutingContext(request_id=request_id, tenant="t", text=text, embedding=embedding)


def tiny_router(embedder_version: str = "hash-8-v1") -> RouterModel:
    return RouterModel(
        version="tiny",
        embedder_version=embedder_version,
        weights=np.zeros(8),
        intercept=0.0,
        calibration=(1.0, 0.0),
        default_threshold=0.3,
        reference_histogram=[1.0],
        reference_size=1000,
    )


@pytest.mark.parametrize(
    ("policy", "tier"), [("always_strong", Tier.STRONG), ("always_weak", Tier.WEAK)]
)
async def test_fixed_policies_need_no_model_or_artifact(policy: Any, tier: Tier) -> None:
    cfg = RoutingConfig(policy=policy, artifact="does/not/exist")
    decision = await build_policy(cfg, HashEmbedder()).route(ctx())
    assert (decision.tier, decision.policy, decision.score) == (tier, policy, None)


async def test_random_policy_repeats_itself_and_hits_its_fraction() -> None:
    ids = [f"req-{i}" for i in range(10_000)]
    first = [(await RandomPolicy(0.3, "s").route(ctx(i))).tier for i in ids]
    replay = [(await RandomPolicy(0.3, "s").route(ctx(i))).tier for i in ids]
    other_seed = [(await RandomPolicy(0.3, "s2").route(ctx(i))).tier for i in ids]
    assert first == replay
    assert first != other_seed
    # 4 standard errors of a 0.3 share over 10,000 requests.
    assert first.count(Tier.STRONG) / len(ids) == pytest.approx(0.3, abs=0.0184)


@pytest.mark.parametrize(
    ("score", "tier"), [(0.39, Tier.WEAK), (0.4, Tier.STRONG), (0.41, Tier.STRONG)]
)
async def test_learned_sends_scores_at_the_threshold_to_strong(score: float, tier: Tier) -> None:
    decision = await LearnedPolicy(FakeModel(score), SpyEmbedder(), 0.4).route(ctx())
    assert (decision.tier, decision.score, decision.threshold) == (tier, score, 0.4)
    assert decision.policy == "learned"


async def test_supplied_embedding_is_reused() -> None:
    model, embedder = FakeModel(), SpyEmbedder()
    policy = LearnedPolicy(model, embedder, 0.4)
    await policy.route(ctx(embedding=np.ones(8, dtype=np.float32)))
    assert embedder.calls == 0
    await policy.route(ctx())
    assert embedder.calls == 1
    assert model.calls == [([SECRET], (1, 8)), ([SECRET], (1, 8))]


@pytest.mark.parametrize(
    ("model", "embedder", "stage", "error"),
    [
        (FakeModel(), SpyEmbedder(RuntimeError(SECRET)), "embedder", "RuntimeError"),
        (FakeModel(error=KeyError(SECRET)), SpyEmbedder(), "model", "KeyError"),
        (FakeModel(float("nan")), SpyEmbedder(), "model", "ValueError"),
        (FakeModel(1.5), SpyEmbedder(), "model", "ValueError"),
    ],
)
async def test_failures_fall_back_to_strong_without_leaking_the_prompt(
    model: FakeModel,
    embedder: SpyEmbedder,
    stage: str,
    error: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.DEBUG):
        decision = await LearnedPolicy(model, embedder, 0.4).route(ctx("req-9"))
    assert decision.tier is Tier.STRONG
    assert decision.score is None
    assert decision.reason == f"fallback: {stage} failed ({error})"
    assert error in caplog.text
    assert "hunter2" not in caplog.text


async def test_wrong_embedding_size_falls_back_instead_of_failing_the_request() -> None:
    policy = LearnedPolicy(tiny_router(), SpyEmbedder(), 0.4)
    decision = await policy.route(ctx(embedding=np.ones(5, dtype=np.float32)))
    assert decision.tier is Tier.STRONG
    assert decision.reason.startswith("fallback: model failed")


async def test_threshold_comes_from_config_then_from_the_artifact() -> None:
    embedder = SpyEmbedder()
    default = build_policy(RoutingConfig(), embedder, tiny_router())
    assert (await default.route(ctx())).threshold == 0.3
    # 0.0 is a valid threshold (everything strong) and must not be mistaken for "unset".
    override = build_policy(RoutingConfig(threshold=0.0), embedder, tiny_router())
    assert (await override.route(ctx())).threshold == 0.0
    with pytest.raises(ValueError, match="threshold must be set"):
        build_policy(RoutingConfig(), embedder, FakeModel())


def test_startup_refuses_a_missing_or_mismatched_artifact(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        build_policy(RoutingConfig(artifact=str(tmp_path)), SpyEmbedder())
    with pytest.raises(ValueError, match="trained on 'other'"):
        build_policy(RoutingConfig(), SpyEmbedder(), tiny_router("other"))


def test_holdout_wraps_only_when_asked() -> None:
    embedder = SpyEmbedder()
    plain = build_policy(RoutingConfig(threshold=0.4), embedder, FakeModel())
    wrapped = build_policy(
        RoutingConfig(threshold=0.4, holdout_fraction=0.1), embedder, FakeModel()
    )
    assert isinstance(plain, LearnedPolicy)
    assert isinstance(wrapped, HoldoutExperiment)
