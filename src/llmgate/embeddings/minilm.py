"""all-MiniLM-L6-v2 on ONNX Runtime: real sentence embeddings without a PyTorch dependency."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from tokenizers import Padding, Tokenizer, Truncation

from llmgate.interfaces import Vector

# The official wheel reports usage to Microsoft by default. Only read when the library loads.
os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")
import onnxruntime as ort

DEFAULT_DIR = Path(os.environ.get("LLMGATE_MODEL_DIR", "models")) / "all-MiniLM-L6-v2"
MAX_TOKENS = 256


class MiniLMEmbedder:
    dim = 384
    version = "all-MiniLM-L6-v2/256"

    def __init__(self, directory: str | Path = DEFAULT_DIR, *, threads: int = 1) -> None:
        root = Path(directory)
        if not (root / "model.onnx").exists():
            raise FileNotFoundError(f"{root}/model.onnx is missing; run scripts/download_model.py")
        tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        # The published file pads every text to 128 tokens; pad only to the batch's longest.
        tokenizer.padding = Padding()
        tokenizer.truncation = Truncation(max_length=MAX_TOKENS)
        self._tokenizer = tokenizer.compile()
        options = ort.SessionOptions()
        # One thread per call: the gateway gets its parallelism from concurrent requests.
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(root / "model.onnx"), options, providers=["CPUExecutionProvider"]
        )

    def embed_sync(self, texts: Sequence[str], batch_size: int = 32) -> Vector:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        # Similar lengths share a batch, so short texts are not padded to the longest one.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        for start in range(0, len(order), batch_size):
            rows = order[start : start + batch_size]
            encoded = self._tokenizer.encode_batch([texts[i] for i in rows])
            ids = np.array([e.ids for e in encoded], dtype=np.int64)
            mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)
            hidden = self._session.run(
                None,
                {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)},
            )[0]
            weights = mask[..., None].astype(np.float32)
            pooled = (hidden * weights).sum(axis=1) / np.clip(weights.sum(axis=1), 1e-9, None)
            out[rows] = pooled / np.linalg.norm(pooled, axis=1, keepdims=True)
        return out

    async def embed(self, texts: Sequence[str]) -> Vector:
        # Inference is CPU-bound; ONNX Runtime releases the GIL, so a thread keeps the loop free.
        return await asyncio.to_thread(self.embed_sync, texts)
