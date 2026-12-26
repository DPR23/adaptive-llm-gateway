from dataclasses import replace
from pathlib import Path

import pytest

from llmgate.config import RoutingConfig
from llmgate.interfaces import RoutingContext
from llmgate.routing import RouterModel, build_policy

ROOT = Path(__file__).parents[2]
ARTIFACT = ROOT / "artifacts" / "router"
MINILM = ROOT / "models" / "all-MiniLM-L6-v2"


@pytest.mark.model
@pytest.mark.skipif(
    not ((MINILM / "model.onnx").exists() and (ARTIFACT / "router.json").exists()),
    reason="needs the MiniLM files and a trained router",
)
async def test_shipped_router_scores_a_real_prompt() -> None:
    from llmgate.embeddings.minilm import MiniLMEmbedder

    embedder = MiniLMEmbedder(MINILM)
    # No model argument: this also checks that the artifact loads and matches the embedder.
    policy = build_policy(RoutingConfig(artifact=str(ARTIFACT)), embedder)
    ctx = RoutingContext("r1", "t", "A train travels 60 km in 45 minutes. What is its speed?")
    decision = await policy.route(ctx)
    assert decision.score is not None, decision.reason
    assert decision.threshold == RouterModel.load(ARTIFACT).default_threshold

    reused = replace(ctx, embedding=(await embedder.embed([ctx.text]))[0])
    assert (await policy.route(reused)).score == pytest.approx(decision.score)
