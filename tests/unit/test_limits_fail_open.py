"""What happens when Redis is down. None of these tests needs a Redis."""

import asyncio
import logging
from collections.abc import AsyncIterator

import pytest
from redis.exceptions import ConnectionError as RedisConnectionError

from llmgate.interfaces import RateDecision
from llmgate.limits.budget import RedisBudgetStore
from llmgate.limits.redis_client import FailOpen, connect_redis
from llmgate.limits.token_bucket import RedisRateLimiter


@pytest.fixture
async def silent_server() -> AsyncIterator[str]:
    """Accepts connections and never answers, like a host behind a broken network."""
    release = asyncio.Event()

    async def ignore(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        await release.wait()
        writer.close()

    server = await asyncio.start_server(ignore, "127.0.0.1", 0)
    yield f"redis://127.0.0.1:{server.sockets[0].getsockname()[1]}/0"
    release.set()
    server.close()


@pytest.fixture(params=["refused", "silent"])
def dead_redis_url(request: pytest.FixtureRequest, silent_server: str) -> str:
    return silent_server if request.param == "silent" else "redis://127.0.0.1:1/0"


async def test_limiter_and_budget_admit_quickly_when_redis_is_dead(
    dead_redis_url: str, caplog: pytest.LogCaptureFixture
) -> None:
    redis = connect_redis(dead_redis_url)
    limiter = RedisRateLimiter(redis, timeout_s=0.02)
    budgets = RedisBudgetStore(redis, timeout_s=0.02)
    # redis-py's own timeout is 5 s and its default retries wait longer, so 1 s tells them apart.
    async with asyncio.timeout(1):
        for _ in range(3):
            decision = await limiter.acquire("k", capacity=5, refill_per_s=1)
            assert decision == RateDecision(allowed=True, limit=5, remaining=5)
        assert await budgets.spent_nanousd("t") == 0
        assert await budgets.add_nanousd("t", 7) == 7
    await redis.aclose()

    warnings = [record.getMessage() for record in caplog.records]
    assert len(warnings) == 2, "one per component, not one per call"
    assert "requests are not rate limited" in warnings[0]
    assert "budgets are not enforced" in warnings[1]


async def test_a_lost_reply_is_not_retried() -> None:
    """The server may have taken the token before the connection broke; asking again takes two."""
    connections = 0

    async def hang_up(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        nonlocal connections
        connections += 1
        await reader.read(1)
        writer.close()

    server = await asyncio.start_server(hang_up, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    async with connect_redis(f"redis://127.0.0.1:{port}/0") as redis:
        limiter = RedisRateLimiter(redis, timeout_s=5)
        assert (await limiter.acquire("k", capacity=5, refill_per_s=1)).allowed
    server.close()
    assert connections == 1


async def test_repeated_failures_are_counted_not_logged_one_by_one(
    caplog: pytest.LogCaptureFixture,
) -> None:
    now = 0.0
    guard = FailOpen("nothing works", log_interval_s=10, clock=lambda: now)

    async def fail() -> int:
        raise RedisConnectionError("down")

    with caplog.at_level(logging.WARNING):
        for second in range(25):
            now = float(second)
            assert await guard.run(fail(), fallback=-1) == -1
    counts = [record.args[1] for record in caplog.records if isinstance(record.args, tuple)]
    assert counts == [1, 10, 10]


async def test_only_redis_failures_are_swallowed() -> None:
    guard = FailOpen("nothing works")

    async def bug() -> int:
        raise KeyError("programming error")

    with pytest.raises(KeyError):
        await guard.run(bug(), fallback=0)


async def test_cancelling_the_request_is_not_a_redis_failure(
    caplog: pytest.LogCaptureFixture,
) -> None:
    guard = FailOpen("nothing works", timeout_s=30)
    task = asyncio.create_task(guard.run(asyncio.sleep(30, result=1), fallback=0))
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not caplog.records
