"""One set of promises, checked against both response caches."""

from __future__ import annotations

import asyncio
import logging
import os
import uuid
from collections.abc import AsyncIterator
from typing import Any

import asyncpg
import numpy as np
import pytest

from llmgate.cache import MemoryResponseCache, PostgresResponseCache
from llmgate.config import CacheConfig
from llmgate.interfaces import CacheHit, CacheKey, Vector
from llmgate.types import CacheOutcome, ChatRequest, Completion, Message, Usage

DSN = os.environ.get("LLMGATE_TEST_POSTGRES_DSN", "")
DIM = 8

Cache = MemoryResponseCache | PostgresResponseCache


class MemoryBackend:
    def __init__(self) -> None:
        self.now = 1_000.0

    async def cache(self, *, version: str = "v1", guard: Any = None, **cfg: Any) -> Cache:
        options = {} if guard is None else {"guard": guard}
        return MemoryResponseCache(CacheConfig(**cfg), version, clock=lambda: self.now, **options)

    async def advance(self, seconds: float) -> None:
        self.now += seconds

    async def enforce_limit(self, cache: Cache) -> None: ...


class PostgresBackend:
    def __init__(self, pool: asyncpg.Pool) -> None:
        self.pool = pool

    async def cache(self, *, version: str = "v1", guard: Any = None, **cfg: Any) -> Cache:
        options = {} if guard is None else {"guard": guard}
        # A generous timeout: these tests are about results, on a machine that may be busy.
        cache = PostgresResponseCache(
            CacheConfig(**cfg), version, self.pool, dim=DIM, timeout_s=10, **options
        )
        await cache.setup()
        return cache

    async def advance(self, seconds: float) -> None:
        # The database clock cannot be moved, so the entries are.
        await self.pool.execute(
            f"UPDATE llmgate_cache_{DIM} SET expires_at = expires_at - $1 * interval '1 second'",
            seconds,
        )

    async def enforce_limit(self, cache: Cache) -> None:
        assert isinstance(cache, PostgresResponseCache)
        await cache.purge()


Backend = MemoryBackend | PostgresBackend


@pytest.fixture(params=["memory", pytest.param("postgres", marks=pytest.mark.postgres)])
async def backend(request: pytest.FixtureRequest) -> AsyncIterator[Backend]:
    if request.param == "memory":
        yield MemoryBackend()
        return
    if not DSN:
        pytest.skip("LLMGATE_TEST_POSTGRES_DSN is not set")
    schema = f"cache_test_{uuid.uuid4().hex[:12]}"
    async with asyncpg.create_pool(
        DSN, min_size=1, max_size=4, server_settings={"search_path": f"{schema},public"}
    ) as pool:
        await pool.execute(f"CREATE SCHEMA {schema}")
        try:
            yield PostgresBackend(pool)
        finally:
            await pool.execute(f"DROP SCHEMA {schema} CASCADE")


def key(cache: Cache, text: str, tenant: str = "acme", **fields: Any) -> CacheKey:
    history = fields.pop("history", [])
    request = ChatRequest(messages=[*history, Message(role="user", content=text)], **fields)
    found = cache.key_for(tenant, request)
    assert found is not None
    return found


def at(cosine: float, axis: int = 1) -> Vector:
    """A unit vector at a chosen cosine from QUERY."""
    vector = np.zeros(DIM, dtype=np.float32)
    vector[0], vector[axis] = cosine, np.sqrt(1 - cosine**2)
    return vector


QUERY = at(1.0)


def answer(text: str = "answer", finish_reason: str = "stop") -> Completion:
    return Completion(text, Usage(12, 34), finish_reason)


async def test_exact_hit_returns_what_was_stored(backend: Backend) -> None:
    cache = await backend.cache()
    question = key(cache, "What is RAFT?")
    assert await cache.get_exact(question) is None
    await cache.put(question, QUERY, answer(), "small")
    assert await cache.get_exact(question) == CacheHit(
        answer(), "small", CacheOutcome.EXACT, 1.0, "What is RAFT?"
    )
    assert await cache.get_exact(key(cache, "What is Paxos?")) is None


async def test_semantic_hit_returns_the_closest_entry(backend: Backend) -> None:
    cache = await backend.cache(similarity_threshold=0.9)
    for text, cosine in (("near", 0.95), ("nearest", 0.98), ("far", 0.5)):
        await cache.put(key(cache, text), at(cosine), answer(text), "small")
    hit = await cache.get_semantic(key(cache, "new wording"), QUERY)
    assert hit is not None
    assert (hit.outcome, hit.model, hit.matched_text) == (CacheOutcome.SEMANTIC, "small", "nearest")
    assert hit.completion == answer("nearest")
    assert hit.similarity == pytest.approx(0.98, abs=1e-6)


@pytest.mark.parametrize(
    "other",
    [
        {"tenant": "globex"},
        {"history": [Message(role="system", content="Answer in French.")]},
        {
            "history": [
                Message(role="user", content="About Rust:"),
                Message(role="assistant", content="Yes?"),
            ]
        },
        {"max_tokens": 5},
        {"temperature": 0.0},
        {"model": "strong"},
    ],
    ids=["tenant", "system prompt", "history", "max_tokens", "temperature", "model"],
)
async def test_other_partitions_never_match(backend: Backend, other: dict[str, Any]) -> None:
    cache = await backend.cache(similarity_threshold=0.0)
    await cache.put(key(cache, "same question"), QUERY, answer(), "small")
    elsewhere = key(cache, "same question", **other)
    assert await cache.get_exact(elsewhere) is None
    assert await cache.get_semantic(elsewhere, QUERY) is None
    # Nor when the other partition has an entry of its own, however much worse it fits.
    await cache.put(key(cache, "unrelated", **other), at(0.1), answer(), "small")
    hit = await cache.get_semantic(elsewhere, QUERY)
    assert hit is not None
    assert hit.matched_text == "unrelated"


async def test_vectors_of_another_embedder_never_match(backend: Backend) -> None:
    old, new = await backend.cache(version="v1"), await backend.cache(version="v2")
    await old.put(key(old, "q"), QUERY, answer(), "small")
    assert await new.get_semantic(key(new, "q"), QUERY) is None


async def test_entries_expire_and_a_hit_does_not_extend_them(backend: Backend) -> None:
    cache = await backend.cache(ttl_s=100)
    question = key(cache, "q")
    await cache.put(question, QUERY, answer(), "small")
    await backend.advance(90)
    assert await cache.get_exact(question)
    assert await cache.get_semantic(question, QUERY)
    await backend.advance(11)
    assert await cache.get_exact(question) is None
    assert await cache.get_semantic(question, QUERY) is None


async def test_storing_again_replaces_the_answer_and_restarts_the_ttl(backend: Backend) -> None:
    cache = await backend.cache(ttl_s=100)
    question = key(cache, "q")
    await cache.put(question, QUERY, answer("old"), "small")
    await backend.advance(90)
    await cache.put(question, QUERY, answer("new"), "large")
    await backend.advance(90)
    for hit in (await cache.get_exact(question), await cache.get_semantic(question, QUERY)):
        assert hit is not None
        assert (hit.completion.text, hit.model) == ("new", "large")


async def test_expired_neighbours_do_not_hide_a_live_one(backend: Backend) -> None:
    cache = await backend.cache(ttl_s=100)
    for i in range(30):
        await cache.put(key(cache, f"old {i}"), at(0.99), answer(), "small")
    await backend.advance(60)
    await cache.put(key(cache, "live"), at(0.95), answer(), "small")
    await backend.advance(60)
    hit = await cache.get_semantic(key(cache, "new"), QUERY)
    assert hit is not None
    assert hit.matched_text == "live"


async def test_size_is_bounded_and_the_oldest_entries_go_first(backend: Backend) -> None:
    cache = await backend.cache(max_entries=3)
    questions = [key(cache, f"q{i}", tenant=f"t{i % 2}") for i in range(6)]
    for question in questions:
        await cache.put(question, QUERY, answer(), "small")
    await backend.enforce_limit(cache)
    kept = [await cache.get_exact(question) is not None for question in questions]
    assert kept == [False, False, False, True, True, True]


@pytest.mark.parametrize(("cosine", "hit"), [(0.9, True), (0.901, True), (0.899, False)])
async def test_threshold_is_inclusive(backend: Backend, cosine: float, hit: bool) -> None:
    # As a float32, 0.9 is 0.89999998: a plain comparison with the configured 0.9 would miss.
    cache = await backend.cache(similarity_threshold=0.9)
    await cache.put(key(cache, "stored"), at(cosine), answer(), "small")
    assert (await cache.get_semantic(key(cache, "asked"), QUERY) is not None) is hit


async def test_a_vetoed_match_gives_way_to_the_next_candidate(backend: Backend) -> None:
    seen = []

    def guard(query: str, cached: str) -> str | None:
        seen.append((query, cached))
        return "conflict" if cached.startswith("wrong") else None

    cache = await backend.cache(guard=guard)
    for text, cosine in (("wrong 1", 0.99), ("wrong 2", 0.98), ("right", 0.97)):
        await cache.put(key(cache, text), at(cosine), answer(text), "small")
    hit = await cache.get_semantic(key(cache, "asked"), QUERY)
    assert hit is not None
    assert hit.matched_text == "right"
    assert seen == [("asked", "wrong 1"), ("asked", "wrong 2"), ("asked", "right")]


async def test_a_veto_never_lowers_the_threshold(backend: Backend) -> None:
    cache = await backend.cache(
        similarity_threshold=0.95, guard=lambda _, cached: "x" if cached == "wrong" else None
    )
    await cache.put(key(cache, "wrong"), at(0.99), answer(), "small")
    await cache.put(key(cache, "too far"), at(0.94), answer(), "small")
    assert await cache.get_semantic(key(cache, "asked"), QUERY) is None


async def test_the_default_guard_is_used_unless_switched_off(backend: Backend) -> None:
    stored, asked = "Can I take 50 mg of ibuprofen?", "Can I take 5 mg of ibuprofen?"
    for guards in (True, False):
        cache = await backend.cache(guards=guards)
        await cache.put(key(cache, stored), at(0.99), answer(), "small")
        hit = await cache.get_semantic(key(cache, asked), QUERY)
        assert (hit is None) is guards


async def test_a_crashing_guard_is_a_miss(
    backend: Backend, caplog: pytest.LogCaptureFixture
) -> None:
    def guard(query: str, cached: str) -> str | None:
        raise RuntimeError(cached)

    cache = await backend.cache(guard=guard)
    await cache.put(key(cache, "secret"), QUERY, answer(), "small")
    assert await cache.get_semantic(key(cache, "asked"), QUERY) is None
    assert "get_semantic failed: RuntimeError" in caplog.text
    assert "secret" not in caplog.text


@pytest.mark.parametrize("finish_reason", ["length", "content_filter"])
async def test_unfinished_answers_are_not_stored(backend: Backend, finish_reason: str) -> None:
    cache = await backend.cache()
    question = key(cache, "q")
    await cache.put(question, QUERY, answer(finish_reason=finish_reason), "small")
    assert await cache.get_exact(question) is None
    assert await cache.get_semantic(question, QUERY) is None


async def test_an_entry_without_a_vector_is_found_by_text_only(backend: Backend) -> None:
    cache = await backend.cache(similarity_threshold=0.0)
    question = key(cache, "q")
    await cache.put(question, None, answer(), "small")
    assert await cache.get_exact(question)
    assert await cache.get_semantic(question, QUERY) is None


async def test_an_all_zero_vector_matches_nothing_and_hides_nothing(backend: Backend) -> None:
    # What HashEmbedder returns for text without Latin letters or digits.
    zero = np.zeros(DIM, dtype=np.float32)
    cache = await backend.cache()
    for i in range(10):
        await cache.put(key(cache, f"zero {i}"), zero, answer(), "small")
    await cache.put(key(cache, "real"), at(0.95), answer(), "small")
    assert await cache.get_semantic(key(cache, "asked"), zero) is None
    hit = await cache.get_semantic(key(cache, "asked"), QUERY)
    assert hit is not None
    assert hit.matched_text == "real"


async def test_concurrent_use_stays_consistent(
    backend: Backend, caplog: pytest.LogCaptureFixture
) -> None:
    cache = await backend.cache()
    questions = [key(cache, f"q{i}", tenant=f"t{i % 3}") for i in range(12)]

    async def client(n: int) -> None:
        # Every question is written by several clients at once, while others read it.
        question = questions[n % len(questions)]
        await cache.put(question, QUERY, answer(question.text), "small")
        exact = await cache.get_exact(question)
        assert exact is not None
        assert exact.completion.text == question.text
        semantic = await cache.get_semantic(question, QUERY)
        assert semantic is not None

    with caplog.at_level(logging.WARNING, logger="llmgate"):
        await asyncio.gather(*(client(n) for n in range(60)))
    assert caplog.text == ""
