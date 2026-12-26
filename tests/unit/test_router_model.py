"""The served model: the artifact format, and agreement with the library that trained it."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from llmgate.embeddings.minilm import DEFAULT_DIR, MiniLMEmbedder
from llmgate.routing.model import METADATA_FILE, WEIGHTS_FILE, RouterModel

ARTIFACT = Path(__file__).resolve().parents[2] / "artifacts" / "router"


def make_model() -> RouterModel:
    return RouterModel(
        version="v1",
        embedder_version="e1",
        weights=np.array([1.0, -2.0]),
        intercept=0.5,
        calibration=(2.0, -1.0),
        default_threshold=0.4,
        reference_histogram=[0.25, 0.75],
        reference_size=321,
    )


def test_score_applies_weights_then_calibration() -> None:
    # logit = 1*1 - 2*1 + 0.5 = -0.5, then 2 * -0.5 - 1 = -2
    score = make_model().score(["x"], np.array([[1.0, 1.0]], dtype=np.float32))
    assert score == pytest.approx([1 / (1 + np.exp(2))])


def test_save_and_load_keep_everything(tmp_path: Path) -> None:
    model = make_model()
    model.save(tmp_path, provenance={"note": "ignored on load"})
    loaded = RouterModel.load(tmp_path)
    vectors = np.random.default_rng(0).normal(size=(50, 2)).astype(np.float32)
    np.testing.assert_array_equal(loaded.score([""] * 50, vectors), model.score([""] * 50, vectors))
    for name in ("version", "embedder_version", "default_threshold", "reference_histogram"):
        assert getattr(loaded, name) == getattr(model, name)
    assert loaded.reference_size == 321


def test_load_refuses_another_format(tmp_path: Path) -> None:
    make_model().save(tmp_path, provenance={})
    meta = json.loads((tmp_path / METADATA_FILE).read_text())
    (tmp_path / METADATA_FILE).write_text(json.dumps(meta | {"format": 99}))
    with pytest.raises(ValueError, match="retrain"):
        RouterModel.load(tmp_path)


def test_load_refuses_pickled_weights(tmp_path: Path) -> None:
    make_model().save(tmp_path, provenance={})
    np.savez(tmp_path / WEIGHTS_FILE, weights=np.array([{"any": "object"}]), intercept=0.0)
    with pytest.raises(ValueError, match="allow_pickle"):
        RouterModel.load(tmp_path)


def test_embeddings_of_the_wrong_size_are_an_error_not_a_score() -> None:
    with pytest.raises(ValueError):
        make_model().score(["x"], np.ones((1, 3), dtype=np.float32))


def test_committed_artifact_is_usable_and_consistent() -> None:
    model = RouterModel.load(ARTIFACT)
    assert model.embedder_version == MiniLMEmbedder.version
    assert 0 < model.default_threshold < 1
    assert sum(model.reference_histogram) == pytest.approx(1)
    counts = np.array(model.reference_histogram) * model.reference_size
    np.testing.assert_allclose(counts, np.round(counts), atol=1e-6)
    metrics = json.loads((ARTIFACT.parents[1] / "reports/router/metrics.json").read_text())
    assert model.default_threshold == metrics["validation"]["threshold"]
    assert model.reference_size == metrics["rows"]["validation"]


@pytest.mark.model
@pytest.mark.skipif(not (DEFAULT_DIR / "model.onnx").exists(), reason="MiniLM is not downloaded")
async def test_batched_and_single_embedding_give_the_same_score() -> None:
    """Training embeds in padded batches; the gateway embeds one request at a time."""
    texts = ["What is a mutex?", "Prove that the square root of two is irrational. " * 5]
    model, embedder = RouterModel.load(ARTIFACT), MiniLMEmbedder()
    batched = model.score(texts, embedder.embed_sync(texts))
    single = [model.score([text], await embedder.embed([text]))[0] for text in texts]
    np.testing.assert_allclose(single, batched, atol=1e-5)
