"""Redis and Postgres failing under load. Neither may fail a request, lose one or slow it for long,
and both must be in use again soon after they return."""

from __future__ import annotations

import asyncio
import os
import shutil
import signal
import socket
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import asyncpg
import httpx
import pytest
from redis.asyncio import Redis
from redis.exceptions import RedisError
from test_chaos import TENANT, Gateway, config, until, upstream_server

from llmgate.api import app as wiring
from llmgate.observability.request_log import RequestLog
from llmgate.providers.mock import MockProvider

POSTGRES_DSN = os.environ.get("LLMGATE_TEST_POSTGRES_DSN", "")
needs_redis = pytest.mark.skipif(not shutil.which("redis-server"), reason="needs redis-server")
needs_postgres = pytest.mark.skipif(not POSTGRES_DSN, reason="LLMGATE_TEST_POSTGRES_DSN is not set")

Step = Callable[[], Awaitable[None]]


async def ask_many(
    gateway: Gateway, count: int, *, during: Mapping[int, Step] | None = None, **body: Any
) -> list[httpx.Response]:
    """``count`` requests, 20 at a time. ``during[n]`` happens as request n is about to leave."""
    slots = asyncio.Semaphore(20)

    async def one(index: int) -> httpx.Response:
        async with slots:
            if during and index in during:
                await during[index]()
            return await gateway.ask(stream=index % 2 == 0, **body)

    async with asyncio.timeout(10):
        return await asyncio.gather(*(one(i) for i in range(count)))


# --- Redis ----------------------------------------------------------------------------------


class RedisServer:
    """A Redis of our own, so that it can be killed. Keeps nothing on disk."""

    def __init__(self, folder: Path) -> None:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            self.port = probe.getsockname()[1]
        self.url = f"redis://127.0.0.1:{self.port}/0"
        self._folder = folder
        self._process: asyncio.subprocess.Process | None = None

    async def start(self) -> None:
        options = ["--port", str(self.port), "--bind", "127.0.0.1", "--save", "", "--dir"]
        self._process = await asyncio.create_subprocess_exec(
            "redis-server", *options, str(self._folder), stdout=asyncio.subprocess.DEVNULL
        )
        async with Redis.from_url(self.url) as client, asyncio.timeout(5):
            while True:
                try:
                    await client.ping()
                    return
                except (RedisError, OSError):
                    await asyncio.sleep(0.01)

    async def kill(self) -> None:
        self.signal(signal.SIGKILL)
        assert self._process is not None
        await self._process.wait()

    def signal(self, number: signal.Signals) -> None:
        assert self._process is not None
        self._process.send_signal(number)


@pytest.fixture
async def redis_server(tmp_path: Path) -> AsyncIterator[RedisServer]:
    server = RedisServer(tmp_path)
    await server.start()
    yield server
    await server.kill()


@asynccontextmanager
async def gateway_on(redis_server: RedisServer) -> AsyncIterator[Gateway]:
    cfg = config({"up": {"kind": "mock"}}, redis_url=redis_server.url)
    async with Gateway(cfg, providers={"up": MockProvider("up", latency_ms=1)}) as gateway:
        yield gateway


async def assert_limits_work_again(gateway: Gateway) -> None:
    """Tokens are taken from the bucket, and every charge arrives exactly once."""
    pipeline = gateway.pipeline
    await pipeline.drain()
    before, known = await pipeline._budgets.spent_nanousd(TENANT), len(gateway.records)
    answers = await ask_many(gateway, 30, cache=False)
    await pipeline.drain()
    charged = await pipeline._budgets.spent_nanousd(TENANT) - before
    assert charged == sum(record.cost_nanousd for record in gateway.records[known:]) > 0
    # While Redis is away, the limiter reports a full bucket.
    left = [int(r.headers["x-ratelimit-remaining-requests"]) for r in answers]
    assert all(remaining < 10_000 for remaining in left)


async def assert_all_recorded_once(gateway: Gateway) -> None:
    await until(lambda: len(gateway.records) >= len(gateway.asked))
    assert sorted(r.request_id for r in gateway.records) == sorted(gateway.asked)
    # Every connection went back to the pool, broken or not.
    assert (
        gateway.pipeline._limiter._script.registered_client.connection_pool._in_use_connections
        == set()
    )


@needs_redis
@pytest.mark.redis
async def test_redis_dies_and_comes_back(redis_server: RedisServer) -> None:
    async with gateway_on(redis_server) as gateway:
        chaos = {40: redis_server.kill, 120: redis_server.start}
        answers = await ask_many(gateway, 200, during=chaos, cache=False)
        assert {r.status_code for r in answers} == {200}
        await assert_limits_work_again(gateway)
        await assert_all_recorded_once(gateway)


@needs_redis
@pytest.mark.redis
async def test_redis_freezes_and_thaws(redis_server: RedisServer) -> None:
    """Worse than dying: connections stay open, and replies arrive after nobody waits for them."""
    async with gateway_on(redis_server) as gateway:

        async def freeze() -> None:
            redis_server.signal(signal.SIGSTOP)

        async def thaw() -> None:
            redis_server.signal(signal.SIGCONT)

        answers = await ask_many(gateway, 80, during={40: freeze, 60: thaw}, cache=False)
        assert {r.status_code for r in answers} == {200}
        # A late reply read by the next command on its connection would show up here.
        await assert_limits_work_again(gateway)
        await assert_all_recorded_once(gateway)


# --- Postgres -------------------------------------------------------------------------------


class Proxy:
    """Stands between the gateway and Postgres, so that a test can break the network."""

    def __init__(self) -> None:
        self._flowing = asyncio.Event()
        self._flowing.set()
        self._refusing = False
        self._writers: set[asyncio.StreamWriter] = set()

    async def serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self._writers.add(writer)
        try:
            if self._refusing:
                return
            target = urlsplit(POSTGRES_DSN)
            up_reader, up_writer = await asyncio.open_connection(
                target.hostname, target.port or 5432
            )
            self._writers.add(up_writer)
            await asyncio.gather(self._pipe(reader, up_writer), self._pipe(up_reader, writer))
            self._writers.discard(up_writer)
        except OSError:
            pass
        finally:
            self._writers.discard(writer)
            writer.close()

    async def _pipe(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            while data := await reader.read(65536):
                # Late rather than lost, as when TCP repeats what a dead network swallowed.
                await self._flowing.wait()
                writer.write(data)
        finally:
            writer.close()

    async def cut(self) -> None:
        """Every connection breaks, and new ones are closed at once."""
        self._refusing = True
        for writer in self._writers:
            writer.transport.abort()

    async def swallow(self) -> None:
        """Nothing gets through any more, and nobody is told."""
        self._flowing.clear()

    async def restore(self) -> None:
        self._refusing = False
        self._flowing.set()


@pytest.fixture
async def schema() -> AsyncIterator[str]:
    name = f"chaos_{uuid.uuid4().hex[:12]}"
    admin = await asyncpg.connect(POSTGRES_DSN)
    try:
        await admin.execute(f"CREATE SCHEMA {name}")
        yield name
    finally:
        await admin.execute(f"DROP SCHEMA {name} CASCADE")
        await admin.close()


@pytest.fixture
async def proxied(schema: str) -> AsyncIterator[tuple[Proxy, str]]:
    """A proxy, and the DSN that leads through it into a schema of our own."""
    proxy = Proxy()
    server = await asyncio.start_server(proxy.serve, "127.0.0.1", 0)
    target = urlsplit(POSTGRES_DSN)
    port = server.sockets[0].getsockname()[1]
    netloc = f"{target.username}:{target.password}@127.0.0.1:{port}"
    yield (
        proxy,
        urlunsplit(target._replace(netloc=netloc, query=f"search_path={schema},public")),
    )
    await proxy.restore()
    server.close()


class ImpatientLog(RequestLog):
    """The real log with shorter pauses, so that a test sees its retries and its give-up."""

    def __init__(self, *args: Any, **options: Any) -> None:
        super().__init__(*args, **options, flush_interval_s=0.02, backoff_base_s=0.05)

    async def aclose(self, timeout_s: float = 0.3) -> None:
        await super().aclose(timeout_s)


async def logged_ids(schema: str) -> list[str]:
    connection = await asyncpg.connect(POSTGRES_DSN)
    try:
        rows = await connection.fetch(f"SELECT request_id FROM {schema}.request_log")
    finally:
        await connection.close()
    return sorted(row["request_id"] for row in rows)


def config_on(dsn: str, provider: dict[str, Any] | None = None) -> Any:
    providers = {"up": provider or {"kind": "mock"}}
    return config(providers, postgres_dsn=dsn, cache={"backend": "postgres"})


@needs_postgres
@pytest.mark.postgres
@pytest.mark.parametrize("fault", ["cut", "swallow"])
async def test_postgres_becomes_unreachable_and_returns(
    proxied: tuple[Proxy, str], schema: str, fault: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(wiring, "RequestLog", ImpatientLog)
    proxy, dsn = proxied
    async with Gateway(
        config_on(dsn), providers={"up": MockProvider("up", latency_ms=1)}
    ) as gateway:
        await gateway.ask("What is a mutex?")
        await gateway.pipeline.drain()
        assert (await gateway.ask("What is a mutex?")).headers["x-llmgate-cache"] == "exact"

        chaos = {20: getattr(proxy, fault), 60: proxy.restore}
        answers = await ask_many(gateway, 100, during=chaos)
        assert {r.status_code for r in answers} == {200}

        async def cache_answers() -> bool:
            again = await gateway.ask("What is a mutex?")
            assert again.status_code == 200
            return again.headers["x-llmgate-cache"] == "exact"

        async with asyncio.timeout(5):
            while not await cache_answers():
                pass
        await gateway.assert_nothing_is_left()
    # The outage was shorter than the log's patience, so it has every request, once.
    assert await logged_ids(schema) == sorted(gateway.asked)


@needs_postgres
@pytest.mark.postgres
async def test_a_shutdown_that_cuts_streams_off_still_logs_them(
    proxied: tuple[Proxy, str], schema: str
) -> None:
    async with upstream_server() as (upstream, provider):
        gateway = Gateway(config_on(proxied[1], provider), graceful_s=0.05)
        async with gateway:
            upstream.flowing.clear()
            requests = [
                asyncio.create_task(gateway.ask(stream=True, cache=False)) for _ in range(40)
            ]
            await until(lambda: upstream.busy == 40)
            await gateway.stop()
            await asyncio.gather(*requests, return_exceptions=True)
            await gateway.assert_nothing_is_left([upstream])
    assert await logged_ids(schema) == sorted(gateway.asked)


@needs_postgres
@pytest.mark.postgres
async def test_a_dead_postgres_does_not_hold_up_the_shutdown(
    proxied: tuple[Proxy, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(wiring, "RequestLog", ImpatientLog)
    proxy, dsn = proxied
    gateway = Gateway(config_on(dsn), providers={"up": MockProvider("up", latency_ms=1)})
    async with gateway:
        await ask_many(gateway, 20)
        await gateway.pipeline.drain()
        await proxy.swallow()
        gateway.server.should_exit = True
        try:
            # About 1.5 s: the log gives up after 0.3 s here and the pool after 1 s. The bug this
            # guards against waited for ever.
            async with asyncio.timeout(5):
                await asyncio.shield(gateway._running)
        finally:
            # Lets a shutdown that hangs finish, so that nothing outlives the test.
            await proxy.restore()


@needs_redis
@pytest.mark.redis
async def test_a_frozen_redis_does_not_hold_up_the_shutdown(redis_server: RedisServer) -> None:
    async with gateway_on(redis_server) as gateway:
        await ask_many(gateway, 20, cache=False)
        redis_server.signal(signal.SIGSTOP)
        answers = await ask_many(gateway, 20, cache=False)
        assert {r.status_code for r in answers} == {200}
        gateway.server.should_exit = True
        async with asyncio.timeout(3):
            await asyncio.shield(gateway._running)
        await assert_all_recorded_once(gateway)
