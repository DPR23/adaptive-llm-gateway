"""In-process response cache. Not shared between replicas and lost on restart."""

from __future__ import annotations

import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from llmgate.cache.guards import conflicts
from llmgate.cache.keys import cache_key, exact_key
from llmgate.cache.matching import MAX_CANDIDATES, Guard, failure_is_miss, first_safe
from llmgate.config import CacheConfig
from llmgate.interfaces import CacheHit, CacheKey, Vector
from llmgate.types import CacheOutcome, ChatRequest, Completion


class VectorTable:
    """Unit vectors in one contiguous matrix, so a single matrix product scores all of them.

    Capacity doubles when full and halves when a quarter full, which keeps add and remove O(1)
    amortised. It starts at one row because most partitions (one per conversation turn) stay there.
    """

    def __init__(self, dim: int) -> None:
        self._matrix = np.empty((1, dim), dtype=np.float32)
        self._keys: list[str] = []
        self._rows: dict[str, int] = {}

    def __len__(self) -> int:
        return len(self._keys)

    def __contains__(self, key: str) -> bool:
        return key in self._rows

    @property
    def capacity(self) -> int:
        return len(self._matrix)

    def add(self, key: str, vector: Vector) -> None:
        row = len(self._keys)
        if row == self.capacity:
            self._resize(2 * self.capacity)
        self._matrix[row] = vector
        self._keys.append(key)
        self._rows[key] = row

    def remove(self, key: str) -> None:
        # The last row moves into the gap, so the used rows stay contiguous.
        row, last_key = self._rows.pop(key), self._keys.pop()
        if last_key != key:
            self._matrix[row] = self._matrix[len(self._keys)]
            self._keys[row] = last_key
            self._rows[last_key] = row
        if 0 < len(self._keys) <= self.capacity // 4:
            self._resize(self.capacity // 2)

    def nearest(self, vector: Vector, limit: int) -> list[tuple[str, float]]:
        """Up to ``limit`` keys with their cosine similarity, best first."""
        scores = self._matrix[: len(self._keys)] @ vector
        if len(scores) > limit:
            rows = np.argpartition(scores, -limit)[-limit:]
        else:
            rows = np.arange(len(scores))
        rows = rows[np.argsort(-scores[rows])]
        return [(self._keys[row], float(scores[row])) for row in rows]

    def _resize(self, capacity: int) -> None:
        used = len(self._keys)
        matrix = np.empty((capacity, self._matrix.shape[1]), dtype=np.float32)
        matrix[:used] = self._matrix[:used]
        self._matrix = matrix


@dataclass(frozen=True, slots=True)
class _Entry:
    partition: str
    text: str
    completion: Completion
    model: str
    expires_at: float


class MemoryResponseCache:
    """Exact lookup by dict, semantic lookup by brute force: every similarity is exact.

    No method awaits anything, so each runs to completion on the event loop and needs no lock.
    """

    def __init__(
        self,
        cfg: CacheConfig,
        embedder_version: str,
        *,
        clock: Callable[[], float] = time.time,
        guard: Guard = conflicts,
    ) -> None:
        self._cfg = cfg
        self._embedder_version = embedder_version
        self._clock = clock
        self._guard = guard
        # Least recently used first.
        self._entries: OrderedDict[str, _Entry] = OrderedDict()
        # Oldest put first. With one TTL for all, that is also the order in which entries expire.
        self._by_age: OrderedDict[str, None] = OrderedDict()
        self._vectors: dict[str, VectorTable] = {}

    def __len__(self) -> int:
        return len(self._entries)

    def key_for(self, tenant: str, request: ChatRequest) -> CacheKey | None:
        return cache_key(tenant, request, self._embedder_version)

    async def get_exact(self, key: CacheKey) -> CacheHit | None:
        with failure_is_miss("get_exact"):
            self._drop_expired()
            if key.exact in self._entries:
                self._entries.move_to_end(key.exact)
                return self._hit(key.exact, CacheOutcome.EXACT, 1.0)
        return None

    async def get_semantic(self, key: CacheKey, embedding: Vector) -> CacheHit | None:
        with failure_is_miss("get_semantic"):
            self._drop_expired()
            table = self._vectors.get(key.partition)
            if table is None:
                return None
            hits = (
                self._hit(exact, CacheOutcome.SEMANTIC, similarity)
                for exact, similarity in table.nearest(embedding, MAX_CANDIDATES)
            )
            hit = first_safe(key.text, hits, self._cfg, self._guard)
            if hit is not None:
                self._entries.move_to_end(exact_key(key.partition, hit.matched_text))
            return hit
        return None

    async def put(
        self, key: CacheKey, embedding: Vector | None, completion: Completion, model: str
    ) -> None:
        # Anything else is cut short or filtered, and would be replayed to everyone who asks.
        if completion.finish_reason != "stop":
            return
        with failure_is_miss("put"):
            self._drop_expired()
            if key.exact in self._entries:
                self._remove(key.exact)
            if embedding is not None:
                if key.partition not in self._vectors:
                    self._vectors[key.partition] = VectorTable(embedding.size)
                self._vectors[key.partition].add(key.exact, embedding)
            self._entries[key.exact] = _Entry(
                key.partition, key.text, completion, model, self._clock() + self._cfg.ttl_s
            )
            self._by_age[key.exact] = None
            while len(self._entries) > self._cfg.max_entries:
                self._remove(next(iter(self._entries)))

    def _hit(self, exact: str, outcome: CacheOutcome, similarity: float) -> CacheHit:
        entry = self._entries[exact]
        return CacheHit(entry.completion, entry.model, outcome, similarity, entry.text)

    def _drop_expired(self) -> None:
        now = self._clock()
        while self._by_age:
            oldest = next(iter(self._by_age))
            if self._entries[oldest].expires_at > now:
                return
            self._remove(oldest)

    def _remove(self, exact: str) -> None:
        entry = self._entries.pop(exact)
        del self._by_age[exact]
        table = self._vectors.get(entry.partition)
        if table is not None and exact in table:
            table.remove(exact)
            if not len(table):
                del self._vectors[entry.partition]
