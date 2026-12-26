"""What only the in-process cache promises; test_cache_backends.py covers what both share."""

from __future__ import annotations

import logging

import numpy as np
import pytest

from llmgate.cache.memory import MemoryResponseCache, VectorTable
from llmgate.config import CacheConfig
from llmgate.interfaces import CacheKey, Vector
from llmgate.types import ChatRequest, Completion, Message, Usage

DIM = 16


def unit(rng: np.random.Generator) -> Vector:
    vector = rng.standard_normal(DIM).astype(np.float32)
    return np.asarray(vector / np.linalg.norm(vector), dtype=np.float32)


def test_vector_table_agrees_with_a_plain_dict_under_random_edits() -> None:
    rng = np.random.default_rng(0)
    table, expected = VectorTable(DIM), {}
    for step in range(2_000):
        # Mostly grow, then mostly shrink, so rows move in both directions.
        if not expected or rng.random() < (0.7 if step < 1_000 else 0.3):
            expected[str(step)] = unit(rng)
            table.add(str(step), expected[str(step)])
        else:
            victim = str(rng.choice(list(expected)))
            del expected[victim]
            table.remove(victim)
        assert len(table) == len(expected)
        assert not expected or table.capacity <= 4 * len(expected)
        if step % 50 == 0 and expected:
            query = unit(rng)
            scores = {key: float(vector @ query) for key, vector in expected.items()}
            best = sorted(scores, key=scores.__getitem__, reverse=True)[:5]
            found = table.nearest(query, 5)
            assert [key for key, _ in found] == best
            assert [score for _, score in found] == pytest.approx(
                [scores[key] for key in best], abs=1e-6
            )


def test_adding_a_row_does_not_copy_the_matrix_every_time(monkeypatch: pytest.MonkeyPatch) -> None:
    copied = 0
    resize = VectorTable._resize

    def counting(self: VectorTable, capacity: int) -> None:
        nonlocal copied
        copied += len(self)
        resize(self, capacity)

    monkeypatch.setattr(VectorTable, "_resize", counting)
    rng, table = np.random.default_rng(0), VectorTable(DIM)
    for i in range(5_000):
        table.add(str(i), unit(rng))
    # Doubling copies fewer rows in total than were added twice over. Re-stacking copies millions.
    assert copied < 2 * 5_000


def key_for(cache: MemoryResponseCache, text: str, system: str = "") -> CacheKey:
    messages = [Message(role="system", content=system), Message(role="user", content=text)]
    key = cache.key_for("acme", ChatRequest(messages=messages))
    assert key is not None
    return key


ANSWER = Completion("answer", Usage(1, 1))


async def test_the_least_recently_used_entry_is_evicted_across_partitions() -> None:
    cache = MemoryResponseCache(CacheConfig(max_entries=3), "v1")
    basis = np.eye(DIM, dtype=np.float32)
    keys = [key_for(cache, f"q{i}", system=f"prompt {i}") for i in range(4)]
    for key, vector in zip(keys[:3], basis, strict=False):
        await cache.put(key, vector, ANSWER, "m")
    # Both kinds of hit count as use, so entry 2 is now the oldest.
    assert await cache.get_exact(keys[0])
    assert await cache.get_semantic(keys[1], basis[1])

    await cache.put(keys[3], basis[3], ANSWER, "m")

    assert len(cache) == 3
    assert [await cache.get_exact(key) is not None for key in keys] == [True, True, False, True]


async def test_expired_entries_leave_before_live_ones() -> None:
    now = 0.0
    cache = MemoryResponseCache(CacheConfig(max_entries=2, ttl_s=10), "v1", clock=lambda: now)
    old, live, new = (key_for(cache, text) for text in ("old", "live", "new"))
    await cache.put(old, None, ANSWER, "m")
    now = 9.0
    await cache.put(live, None, ANSWER, "m")
    await cache.get_exact(old)
    now = 11.0
    await cache.put(new, None, ANSWER, "m")
    assert await cache.get_exact(live)
    assert await cache.get_exact(new)


async def test_empty_partitions_are_released() -> None:
    cache = MemoryResponseCache(CacheConfig(max_entries=1), "v1")
    for i in range(20):
        await cache.put(
            key_for(cache, "q", system=str(i)), np.eye(DIM, dtype=np.float32)[0], ANSWER, "m"
        )
    assert len(cache._vectors) == 1


async def test_a_broken_vector_is_a_miss_and_logs_no_prompt(
    caplog: pytest.LogCaptureFixture,
) -> None:
    cache = MemoryResponseCache(CacheConfig(), "v1")
    key = key_for(cache, "my secret")
    await cache.put(key, np.eye(DIM, dtype=np.float32)[0], ANSWER, "m")
    with caplog.at_level(logging.DEBUG):
        assert await cache.get_semantic(key, np.ones(3, dtype=np.float32)) is None
    assert "get_semantic failed: ValueError" in caplog.text
    assert "secret" not in caplog.text
