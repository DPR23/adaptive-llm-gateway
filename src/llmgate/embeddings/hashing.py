"""A dependency-free embedder for tests and demos. Captures word overlap, not meaning."""

from __future__ import annotations

import re
import zlib
from collections.abc import Sequence

import numpy as np

from llmgate.interfaces import Vector

_WORD = re.compile(r"[a-z0-9]+")


class HashEmbedder:
    def __init__(self, dim: int = 384) -> None:
        self.dim = dim
        self.version = f"hash-{dim}-v1"

    async def embed(self, texts: Sequence[str]) -> Vector:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in _WORD.findall(text.lower()):
                digest = zlib.crc32(word.encode())
                out[row, digest % self.dim] += 1.0 if digest & 0x80000000 else -1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return np.asarray(out / np.where(norms == 0, 1.0, norms), dtype=np.float32)
