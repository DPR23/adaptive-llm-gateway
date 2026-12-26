import numpy as np
import pytest

from llmgate.embeddings.hashing import HashEmbedder
from llmgate.embeddings.minilm import DEFAULT_DIR, MiniLMEmbedder

needs_model = pytest.mark.skipif(
    not (DEFAULT_DIR / "model.onnx").exists(), reason="run scripts/download_model.py"
)


async def test_hash_embedder_is_normalised_and_ignores_case_and_order() -> None:
    vectors = await HashEmbedder().embed(["Reset my password", "password MY reset", "", "!!"])
    assert vectors.dtype == np.float32
    assert np.linalg.norm(vectors[0]) == pytest.approx(1.0)
    assert vectors[0] @ vectors[1] == pytest.approx(1.0)
    assert not vectors[2:].any()  # no words, no direction, and no division by zero


def test_missing_model_says_how_to_get_it(tmp_path: object) -> None:
    with pytest.raises(FileNotFoundError, match=r"download_model\.py"):
        MiniLMEmbedder(str(tmp_path))


@pytest.mark.model
@needs_model
async def test_minilm_places_paraphrases_close_together() -> None:
    a, b, c = await MiniLMEmbedder().embed(
        [
            "How do I reset my password?",
            "I forgot my password, how can I change it?",
            "What is the capital of France?",
        ]
    )
    assert a @ b > 0.8
    assert a @ c < 0.3


@pytest.mark.model
@needs_model
def test_minilm_does_not_depend_on_the_batch() -> None:
    # Batches are sorted by length and padded: neither may change a text's vector or its position.
    texts = ["short", "a much longer question " * 20, "medium length text here", "word " * 2000]
    embedder = MiniLMEmbedder()
    together = embedder.embed_sync(texts, batch_size=2)
    alone = np.concatenate([embedder.embed_sync([text]) for text in texts])
    assert np.allclose(together, alone, atol=1e-5)
    assert np.allclose(np.linalg.norm(together, axis=1), 1.0, atol=1e-5)
