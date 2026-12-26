"""What only the Postgres cache promises: start-up, filtered vector search, purge and outages."""

from __future__ import annotations

import asyncio
import os
import uuid
from collections.abc import AsyncIterator
from contextlib import suppress
from typing import Any
from urllib.parse import urlsplit

import asyncpg
import numpy as np
import pytest

from llmgate.cache import PostgresResponseCache, postgres
from llmgate.config import CacheConfig
from llmgate.interfaces import CacheKey, Vector
from llmgate.types import ChatRequest, Completion, Message, Usage

DSN = os.environ.get("LLMGATE_TEST_POSTGRES_DSN", "")
pytestmark = [
    pytest.mark.postgres,
    pytest.mark.skipif(not DSN, reason="LLMGATE_TEST_POSTGRES_DSN is not set"),
]

DIM = 8
TABLE = f"llmgate_cache_{DIM}"
QUERY: Vector = np.eye(DIM, dtype=np.float32)[0]
ANSWER = Completion("answer", Usage(1, 1))


def pool_for(schema: str, dsn: str = DSN, **settings: str) -> Any:
    return asyncpg.create_pool(
        dsn,
        min_size=0,
        max_size=2,
        server_settings={"search_path": f"{schema},public", **settings},
    )


def cache_on(pool: Any, *, timeout_s: float = 10, **cfg: Any) -> PostgresResponseCache:
    return PostgresResponseCache(CacheConfig(**cfg), "v1", pool, dim=DIM, timeout_s=timeout_s)


def key(cache: PostgresResponseCache, text: str, tenant: str = "acme") -> CacheKey:
    found = cache.key_for(tenant, ChatRequest(messages=[Message(role="user", content=text)]))
    assert found is not None
    return found


@pytest.fixture
async def schema() -> AsyncIterator[str]:
    name = f"cache_test_{uuid.uuid4().hex[:12]}"
    admin = await asyncpg.connect(DSN)
    try:
        await admin.execute(f"CREATE SCHEMA {name}")
        yield name
    finally:
        await admin.execute(f"DROP SCHEMA {name} CASCADE")
        await admin.close()


async def test_replicas_can_start_at_the_same_time(schema: str) -> None:
    async with pool_for(schema) as a, pool_for(schema) as b, pool_for(schema) as c:
        await asyncio.gather(*(cache_on(pool).setup() for pool in (a, b, c, a, b, c)))


async def test_embedders_of_different_sizes_do_not_share_a_table(schema: str) -> None:
    async with pool_for(schema) as pool:
        for dim in (4, 6):
            cache = PostgresResponseCache(CacheConfig(), "v1", pool, dim=dim, timeout_s=10)
            await cache.setup()
            question = key(cache, "q")
            await cache.put(question, np.eye(dim, dtype=np.float32)[0], ANSWER, "m")
            assert await cache.get_semantic(question, np.eye(dim, dtype=np.float32)[0])


async def test_a_question_every_tenant_asks_is_found_in_each(schema: str) -> None:
    """Every tenant stores its own wording; the index alone sees only the 40 nearest of 300."""
    # Without these settings Postgres would not touch the vector index of such a small table.
    use_index = {"enable_seqscan": "off", "enable_bitmapscan": "off", "enable_sort": "off"}
    async with pool_for(schema, **use_index) as pool:
        cache = cache_on(pool)
        await cache.setup()
        rng = np.random.default_rng(0)
        for i in range(300):
            wording = QUERY + 0.05 * rng.standard_normal(DIM).astype(np.float32)
            wording /= np.linalg.norm(wording)
            await cache.put(key(cache, "q", tenant=f"t{i}"), wording, ANSWER, "m")
        naive = f"""
            SELECT 1 FROM {TABLE} WHERE partition = $1
            ORDER BY embedding <=> $2::real[]::vector LIMIT 5
        """
        tenants = [key(cache, "asked", tenant=f"t{i}") for i in range(0, 300, 10)]
        lost = [t for t in tenants if not await pool.fetch(naive, t.partition, QUERY.tolist())]
        assert len(lost) > len(tenants) / 2, "the hazard this test is about did not occur"
        for tenant in tenants:
            assert await cache.get_semantic(tenant, QUERY)


async def test_a_large_partition_is_searched_through_the_index(
    schema: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(postgres, "_EXACT_SCAN_ROWS", 10)
    async with pool_for(schema, enable_seqscan="off", enable_sort="off") as pool:
        cache = cache_on(pool, similarity_threshold=0.5)
        await cache.setup()
        rng = np.random.default_rng(0)
        # 150 rows of another tenant are closer to the query than any of the 11 that may match.
        for i in range(161):
            mine = i >= 150
            vector = QUERY + (0.2 if mine else 0.05) * rng.standard_normal(DIM).astype(np.float32)
            vector /= np.linalg.norm(vector)
            question = key(cache, f"q{i}", tenant="acme" if mine else "globex")
            await cache.put(question, vector, ANSWER, "m")
        hit = await cache.get_semantic(key(cache, "asked"), QUERY)
        assert hit is not None
        assert int(hit.matched_text[1:]) >= 150
        assert await index_scans(pool, schema) == 1


async def index_scans(pool: Any, schema: str) -> int:
    async with pool.acquire() as conn:
        await conn.execute("SELECT pg_stat_force_next_flush()")
        await conn.execute("SELECT pg_stat_clear_snapshot()")
        return int(
            await conn.fetchval(
                "SELECT idx_scan FROM pg_stat_user_indexes "
                "WHERE schemaname = $1 AND indexrelname = $2",
                schema,
                f"{TABLE}_embedding",
            )
        )


async def test_puts_trigger_the_purge(schema: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(postgres, "_PURGE_EVERY_PUTS", 5)
    async with pool_for(schema) as pool:
        cache = cache_on(pool, max_entries=2)
        await cache.setup()
        for i in range(6):
            await cache.put(key(cache, f"q{i}"), QUERY, ANSWER, "m")
        assert await pool.fetchval(f"SELECT count(*) FROM {TABLE}") == 2


async def test_one_purge_deletes_at_most_one_batch(
    schema: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(postgres, "_PURGE_BATCH", 3)
    async with pool_for(schema) as pool:
        cache = cache_on(pool)
        await cache.setup()
        for i in range(5):
            await cache.put(key(cache, f"q{i}"), None, ANSWER, "m")
        await pool.execute(f"UPDATE {TABLE} SET expires_at = now() - interval '1 second'")
        left = []
        for _ in range(3):
            await cache.purge()
            left.append(await pool.fetchval(f"SELECT count(*) FROM {TABLE}"))
        assert left == [2, 0, 0]


async def test_purge_does_not_wait_for_rows_another_replica_holds(schema: str) -> None:
    async with pool_for(schema) as pool:
        cache = cache_on(pool)
        await cache.setup()
        for i in range(3):
            await cache.put(key(cache, f"q{i}"), None, ANSWER, "m")
        await pool.execute(f"UPDATE {TABLE} SET expires_at = now() - interval '1 second'")
        async with pool.acquire() as other, other.transaction():
            await other.fetch(f"SELECT 1 FROM {TABLE} WHERE query = 'q0' FOR UPDATE")
            async with asyncio.timeout(5):
                await cache.purge()
        assert await pool.fetchval(f"SELECT array_agg(query) FROM {TABLE}") == ["q0"]


async def test_a_database_error_is_a_miss_and_logs_no_prompt(
    schema: str, caplog: pytest.LogCaptureFixture
) -> None:
    async with pool_for(schema) as pool:
        cache = cache_on(pool)
        await cache.setup()
        # Postgres cannot store a NUL character and quotes the text when it says so.
        question = key(cache, "my secret \0")
        await cache.put(question, QUERY, ANSWER, "m")
        assert await cache.get_exact(question) is None
        assert "put failed" in caplog.text
        assert "secret" not in caplog.text


async def test_a_blocked_query_times_out_as_a_miss_and_the_cache_recovers(
    schema: str, caplog: pytest.LogCaptureFixture
) -> None:
    async with pool_for(schema) as pool:
        cache = cache_on(pool)
        await cache.setup()
        question = key(cache, "q")
        await cache.put(question, QUERY, ANSWER, "m")
        impatient = cache_on(pool, timeout_s=0.05)
        blocker = await asyncpg.connect(DSN)
        try:
            async with blocker.transaction():
                await blocker.execute(f"LOCK TABLE {schema}.{TABLE}")
                # The limit is far above the timeout; it only stops a hang from blocking the run.
                async with asyncio.timeout(10):
                    assert await impatient.get_exact(question) is None
                    assert await impatient.get_semantic(question, QUERY) is None
                    await impatient.put(question, QUERY, ANSWER, "m")
        finally:
            await blocker.close()
        assert caplog.text.count("TimeoutError") >= 3
        assert await cache.get_exact(question)


async def test_an_unreachable_database_is_a_miss(caplog: pytest.LogCaptureFixture) -> None:
    async with pool_for("public", "postgresql://nobody:x@127.0.0.1:1/none") as pool:
        cache = cache_on(pool)
        question = key(cache, "q")
        assert await cache.get_exact(question) is None
        assert await cache.get_semantic(question, QUERY) is None
        await cache.put(question, QUERY, ANSWER, "m")
    assert "get_exact failed" in caplog.text


async def test_a_server_that_stops_answering_is_a_miss(schema: str) -> None:
    """A dead network path: nothing is refused, nothing arrives, not even the cancel request."""
    url = urlsplit(DSN)
    stalled = False

    async def copy(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        while data := await reader.read(65536):
            if not stalled:
                writer.write(data)
        writer.close()

    async def relay(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        up_reader, up_writer = await asyncio.open_connection(url.hostname, url.port)
        with suppress(ConnectionError):
            await asyncio.gather(copy(reader, up_writer), copy(up_reader, writer))

    proxy = await asyncio.start_server(relay, "127.0.0.1", 0)
    port = proxy.sockets[0].getsockname()[1]
    async with pool_for(schema) as direct:
        await cache_on(direct).setup()
    pool = pool_for(
        schema, url._replace(netloc=f"{url.username}:{url.password}@127.0.0.1:{port}").geturl()
    )
    try:
        await pool
        question = key(cache_on(pool), "q")
        await cache_on(pool).put(question, QUERY, ANSWER, "m")
        assert await cache_on(pool).get_exact(question)
        stalled = True
        async with asyncio.timeout(10):
            assert await cache_on(pool, timeout_s=0.05).get_exact(question) is None
    finally:
        pool.terminate()
        proxy.close()
