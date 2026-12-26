from __future__ import annotations

import asyncio
import json
import os
import uuid
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime
from urllib.parse import urlsplit

import asyncpg
import pytest

from llmgate.observability import RequestLog
from llmgate.types import (
    AttemptRecord,
    CacheOutcome,
    RequestRecord,
    RouteDecision,
    Tier,
    Usage,
)

DSN = os.environ.get("LLMGATE_TEST_POSTGRES_DSN", "")
pytestmark = [
    pytest.mark.postgres,
    pytest.mark.skipif(not DSN, reason="LLMGATE_TEST_POSTGRES_DSN is not set"),
]


class FlakyProxy:
    """A TCP hop in front of the shared Postgres, so a test can cut the connection for real."""

    def __init__(self) -> None:
        url = urlsplit(DSN)
        self._upstream = (url.hostname or "127.0.0.1", url.port or 5432)
        self._writers: list[asyncio.StreamWriter] = []
        self._up = True
        self._stalled = False
        self.port = 0

    async def start(self) -> asyncio.Server:
        server = await asyncio.start_server(self._accept, "127.0.0.1", 0)
        self.port = server.sockets[0].getsockname()[1]
        return server

    async def _accept(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        if not self._up:
            writer.close()
            return
        self._writers.append(writer)
        if self._stalled:
            return
        up_reader, up_writer = await asyncio.open_connection(*self._upstream)
        self._writers.append(up_writer)
        await asyncio.gather(self._copy(reader, up_writer), self._copy(up_reader, writer))

    async def _copy(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            while data := await reader.read(65536):
                if not self._stalled:
                    writer.write(data)
                    await writer.drain()
        except OSError:
            pass
        finally:
            writer.close()

    def cut(self) -> None:
        self._up = False
        for writer in self._writers:
            writer.close()
        self._writers.clear()

    def restore(self) -> None:
        self._up = True

    def stall(self) -> None:
        """Swallow every byte while connections stay open, as a broken network path does."""
        self._stalled = True


@pytest.fixture
async def schema() -> AsyncIterator[str]:
    name = f"obs_{uuid.uuid4().hex[:12]}"
    admin = await asyncpg.connect(DSN)
    await admin.execute(f"CREATE SCHEMA {name}")
    yield name
    await admin.execute(f"DROP SCHEMA {name} CASCADE")
    await admin.close()


@pytest.fixture
async def proxy() -> AsyncIterator[FlakyProxy]:
    proxy = FlakyProxy()
    server = await proxy.start()
    yield proxy
    proxy.cut()
    server.close()


@pytest.fixture
async def pool(schema: str, proxy: FlakyProxy) -> AsyncIterator[asyncpg.Pool]:
    dsn = DSN.replace(urlsplit(DSN).netloc.rpartition("@")[2], f"127.0.0.1:{proxy.port}")
    settings = {"search_path": schema}
    pool = await asyncpg.create_pool(dsn, min_size=1, max_size=4, server_settings=settings)
    yield pool
    pool.terminate()


async def rows(schema: str) -> list[asyncpg.Record]:
    """Reads past the proxy, so an outage in the test cannot hide what was stored."""
    connection = await asyncpg.connect(DSN)
    try:
        return await connection.fetch(f"SELECT * FROM {schema}.request_log ORDER BY request_id")
    finally:
        await connection.close()


async def eventually(condition: Callable[[], bool]) -> None:
    for _ in range(1000):
        if condition():
            return
        await asyncio.sleep(0.005)
    pytest.fail("condition was not met in time")


def record(request_id: str = "req-1") -> RequestRecord:
    return RequestRecord(
        request_id=request_id,
        tenant="acme",
        requested_model="auto",
        created_at=1_700_000_000.0,
    )


async def test_every_field_survives_the_round_trip(pool: asyncpg.Pool, schema: str) -> None:
    log = RequestLog(pool)
    await log.setup()
    full = RequestRecord(
        request_id="req-1",
        tenant="acme",
        requested_model="auto",
        status=503,
        stream=True,
        cache=CacheOutcome.SEMANTIC,
        cache_similarity=0.95,
        model="large-1",
        provider="mock-a",
        route=RouteDecision(
            tier=Tier.STRONG, policy="learned", score=0.7, threshold=0.4, arm="holdout", reason="r"
        ),
        usage=Usage(prompt_tokens=11, completion_tokens=22),
        # More than 32 bits: a nano-dollar amount overflows an integer column at 2.15 dollars.
        cost_nanousd=5_000_000_000,
        baseline_cost_nanousd=6_000_000_000,
        latency_s=1.5,
        ttft_s=0.25,
        overhead_s=0.007,
        error_code="all_providers_failed",
        attempts=[AttemptRecord("large-1", "mock-a", "provider_timeout", 1.2, attempt=2)],
        created_at=1_700_000_000.0,
    )
    log.submit(full)
    await log.aclose()

    (row,) = await rows(schema)
    stored = dict(row)
    assert json.loads(stored.pop("attempts")) == [
        {
            "model": "large-1",
            "provider": "mock-a",
            "outcome": "provider_timeout",
            "latency_s": 1.2,
            "attempt": 2,
        }
    ]
    assert stored == {
        "request_id": "req-1",
        "created_at": datetime.fromtimestamp(1_700_000_000, UTC),
        "tenant": "acme",
        "requested_model": "auto",
        "status": 503,
        "error_code": "all_providers_failed",
        "stream": True,
        "cache": "semantic",
        "cache_similarity": 0.95,
        "model": "large-1",
        "provider": "mock-a",
        "route_policy": "learned",
        "route_arm": "holdout",
        "route_tier": "strong",
        "route_score": 0.7,
        "route_threshold": 0.4,
        "route_reason": "r",
        "prompt_tokens": 11,
        "completion_tokens": 22,
        "cost_nanousd": 5_000_000_000,
        "baseline_cost_nanousd": 6_000_000_000,
        "latency_s": 1.5,
        "ttft_s": 0.25,
        "overhead_s": 0.007,
    }


async def test_rows_are_written_in_the_background(pool: asyncpg.Pool, schema: str) -> None:
    log = RequestLog(pool, batch_size=10, flush_interval_s=0.01)
    await log.setup()
    for i in range(25):
        log.submit(record(f"req-{i:02}"))
    await eventually(lambda: not log._queue)
    assert len(await rows(schema)) == 25
    await log.aclose()
    assert log.dropped == 0


async def test_overflow_drops_and_counts_without_blocking(pool: asyncpg.Pool, schema: str) -> None:
    drops: list[int] = []
    log = RequestLog(pool, queue_size=3, flush_interval_s=60, on_drop=drops.append)
    await log.setup()
    for i in range(5):
        log.submit(record(f"req-{i}"))
    assert log.dropped == 2 and drops == [1, 1]
    await log.aclose()
    assert [row["request_id"] for row in await rows(schema)] == ["req-0", "req-1", "req-2"]


async def test_a_short_outage_loses_nothing(
    pool: asyncpg.Pool, schema: str, proxy: FlakyProxy, caplog: pytest.LogCaptureFixture
) -> None:
    log = RequestLog(pool, flush_interval_s=0.01, max_attempts=50, backoff_base_s=0.0)
    await log.setup()
    proxy.cut()
    log.submit(record())
    await eventually(lambda: "write 1 failed" in caplog.text)
    proxy.restore()
    await eventually(lambda: not log._queue)
    assert len(await rows(schema)) == 1
    assert log.dropped == 0
    await log.aclose()


async def test_a_long_outage_gives_up_on_a_batch_counts_it_and_recovers(
    pool: asyncpg.Pool, schema: str, proxy: FlakyProxy
) -> None:
    log = RequestLog(pool, flush_interval_s=0.01, max_attempts=3, backoff_base_s=0.001)
    await log.setup()
    proxy.cut()
    log.submit(record("lost-1"))
    log.submit(record("lost-2"))
    await eventually(lambda: log.dropped == 2)
    proxy.restore()
    log.submit(record("kept"))
    await eventually(lambda: not log._queue)
    assert [row["request_id"] for row in await rows(schema)] == ["kept"]
    await log.aclose()


async def test_a_network_that_swallows_packets_cannot_hold_the_writer(
    pool: asyncpg.Pool, proxy: FlakyProxy
) -> None:
    log = RequestLog(pool, flush_interval_s=0.01, max_attempts=1, write_timeout_s=0.05)
    await log.setup()
    proxy.stall()
    log.submit(record())
    await eventually(lambda: log.dropped == 1)
    await log.aclose()


async def test_closing_during_an_outage_returns_and_counts_what_was_lost(
    pool: asyncpg.Pool, proxy: FlakyProxy
) -> None:
    log = RequestLog(pool, flush_interval_s=60, backoff_base_s=60)
    await log.setup()
    proxy.cut()
    log.submit(record())
    async with asyncio.timeout(2):
        await log.aclose()
    assert log.dropped == 1


async def test_closing_does_not_wait_for_a_stuck_database(pool: asyncpg.Pool, schema: str) -> None:
    log = RequestLog(pool, flush_interval_s=60)
    await log.setup()
    log.submit(record())
    blocker = await asyncpg.connect(DSN)
    transaction = blocker.transaction()
    await transaction.start()
    await blocker.execute(f"LOCK TABLE {schema}.request_log IN ACCESS EXCLUSIVE MODE")
    async with asyncio.timeout(2):
        await log.aclose(timeout_s=0.05)
    assert log.dropped == 1
    await transaction.rollback()
    await blocker.close()


async def test_resending_a_batch_adds_only_what_was_missing(
    pool: asyncpg.Pool, schema: str
) -> None:
    for ids in (["req-1"], ["req-1", "req-2"]):
        log = RequestLog(pool)
        await log.setup()
        for request_id in ids:
            log.submit(record(request_id))
        await log.aclose()
        assert log.dropped == 0
    assert [row["request_id"] for row in await rows(schema)] == ["req-1", "req-2"]


async def test_replicas_can_set_up_at_the_same_time(schema: str) -> None:
    # Open connections first: connecting takes long enough to hide the race.
    settings = {"search_path": schema}
    async with asyncpg.create_pool(DSN, min_size=4, max_size=4, server_settings=settings) as pool:
        logs = [RequestLog(pool) for _ in range(4)]
        await asyncio.gather(*(log.setup() for log in logs))
        for log in logs:
            await log.aclose()


async def test_hostile_text_neither_fails_the_batch_nor_bloats_the_table(
    pool: asyncpg.Pool, schema: str
) -> None:
    log = RequestLog(pool)
    await log.setup()
    hostile = record("req-0")
    hostile.requested_model = "a\x00b\ud800" + "x" * 1_000_000
    log.submit(hostile)
    log.submit(record("req-1"))
    await log.aclose()
    first, _ = await rows(schema)
    assert first["requested_model"].startswith("ab?x") and len(first["requested_model"]) < 200


async def test_an_unusable_record_is_counted_not_raised(pool: asyncpg.Pool) -> None:
    log = RequestLog(pool)
    log.submit(None)  # type: ignore[arg-type]
    assert log.dropped == 1


async def test_records_after_close_are_counted_as_dropped(pool: asyncpg.Pool) -> None:
    log = RequestLog(pool)
    await log.setup()
    await log.aclose()
    log.submit(record())
    assert log.dropped == 1
