"""One suite for both limiters, then what only the shared Redis bucket has to guarantee."""

import asyncio
import os
import random
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from urllib.parse import urlsplit

import pytest
from redis.asyncio import Redis

from llmgate.interfaces import RateDecision, RateLimiter
from llmgate.limits import token_bucket
from llmgate.limits.redis_client import connect_redis
from llmgate.limits.token_bucket import ACQUIRE_LUA, MemoryRateLimiter, RedisRateLimiter

REDIS_URL = os.environ.get("LLMGATE_TEST_REDIS_URL", "")
skip_without_redis = pytest.mark.skipif(not REDIS_URL, reason="LLMGATE_TEST_REDIS_URL is not set")
BACKENDS = ["memory", pytest.param("redis", marks=[pytest.mark.redis, skip_without_redis])]
# Generous, so that a busy test machine cannot make a limiter fail open.
TIMEOUT_S = 10.0
START_US = 1_800_000_000_000_000


@asynccontextmanager
async def redis_namespace() -> AsyncIterator[tuple[Redis, str]]:
    """A client, and a key name no other run uses whose keys are deleted afterwards."""
    name = f"test-{uuid.uuid4().hex}"
    async with connect_redis(REDIS_URL) as client:
        try:
            yield client, name
        finally:
            async for leftover in client.scan_iter(match=f"*{name}*"):
                await client.delete(leftover)


# --- both implementations -------------------------------------------------------------------


@dataclass
class Simulation:
    """A limiter whose clock the test controls."""

    limiter: RateLimiter
    set_clock: Callable[[int], Awaitable[None]]
    key: str


def memory_simulation() -> Simulation:
    now_us = START_US

    async def set_clock(us: int) -> None:
        nonlocal now_us
        now_us = us

    return Simulation(MemoryRateLimiter(clock=lambda: now_us / 1_000_000), set_clock, "k")


@asynccontextmanager
async def redis_simulation(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[Simulation]:
    """The production script with one change: TIME becomes a read of two keys the test sets.

    Key expiry still follows real time. The tests refill at most one token every 5 s, so no bucket
    expires during a run.
    """
    async with redis_namespace() as (redis, name):
        clock_keys = f"{name}:clock-s", f"{name}:clock-us"
        assert ACQUIRE_LUA.count("redis.call('TIME')") == 1
        read_clock = "redis.call('MGET', '{}', '{}')".format(*clock_keys)
        script = ACQUIRE_LUA.replace("redis.call('TIME')", read_clock)
        monkeypatch.setattr(token_bucket, "ACQUIRE_LUA", script)

        async def set_clock(us: int) -> None:
            await redis.mset(dict(zip(clock_keys, divmod(us, 1_000_000), strict=True)))

        await set_clock(START_US)
        yield Simulation(RedisRateLimiter(redis, timeout_s=TIMEOUT_S), set_clock, name)


@pytest.fixture(params=BACKENDS)
async def simulation(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[Simulation]:
    if request.param == "memory":
        yield memory_simulation()
    else:
        async with redis_simulation(monkeypatch) as simulated:
            yield simulated


async def test_a_burst_is_admitted_then_denied(simulation: Simulation) -> None:
    decisions = [
        await simulation.limiter.acquire(simulation.key, capacity=3, refill_per_s=0.1)
        for _ in range(4)
    ]
    assert decisions == [
        RateDecision(True, 3, 2),
        RateDecision(True, 3, 1),
        RateDecision(True, 3, 0),
        RateDecision(False, 3, 0, retry_after=10.0),
    ]


async def test_retry_after_is_exact_to_the_microsecond(simulation: Simulation) -> None:
    # 7 per minute does not divide evenly, which is where float arithmetic would be off by a bit.
    async def acquire() -> RateDecision:
        return await simulation.limiter.acquire(simulation.key, capacity=2, refill_per_s=7 / 60)

    await acquire()
    await acquire()
    await simulation.set_clock(START_US + 1_234_567)
    wait_us = round((await acquire()).retry_after * 1_000_000)
    await simulation.set_clock(START_US + 1_234_567 + wait_us - 1)
    assert not (await acquire()).allowed
    await simulation.set_clock(START_US + 1_234_567 + wait_us)
    assert (await acquire()).allowed


async def test_idle_time_never_saves_up_more_than_the_capacity(simulation: Simulation) -> None:
    for start in (START_US, START_US + 3_600_000_000):
        await simulation.set_clock(start)
        allowed = [
            (await simulation.limiter.acquire(simulation.key, capacity=4, refill_per_s=0.1)).allowed
            for _ in range(6)
        ]
        assert allowed == [True] * 4 + [False] * 2


async def test_long_run_rate_is_the_burst_plus_the_refill(simulation: Simulation) -> None:
    admitted = 0
    for second in range(600):
        await simulation.set_clock(START_US + second * 1_000_000)
        decision = await simulation.limiter.acquire(simulation.key, capacity=5, refill_per_s=1 / 6)
        admitted += decision.allowed
    assert admitted == 5 + 599 // 6


async def test_keys_do_not_share_tokens(simulation: Simulation) -> None:
    for name in ("a", "b"):
        key = f"{simulation.key}:{name}"
        assert (await simulation.limiter.acquire(key, capacity=1, refill_per_s=0.1)).allowed
        assert not (await simulation.limiter.acquire(key, capacity=1, refill_per_s=0.1)).allowed


async def test_a_denied_request_takes_nothing(simulation: Simulation) -> None:
    async def acquire(cost: int) -> RateDecision:
        return await simulation.limiter.acquire(
            simulation.key, capacity=5, refill_per_s=0.1, cost=cost
        )

    assert (await acquire(3)).remaining == 2
    assert await acquire(4) == RateDecision(False, 5, 2, retry_after=20.0)
    assert await acquire(2) == RateDecision(True, 5, 0)


async def test_wait_stays_bounded_when_the_clock_steps_back(simulation: Simulation) -> None:
    for _ in range(2):
        await simulation.limiter.acquire(simulation.key, capacity=2, refill_per_s=0.1)
    await simulation.set_clock(START_US - 3_600_000_000)
    decision = await simulation.limiter.acquire(simulation.key, capacity=2, refill_per_s=0.1)
    assert decision == RateDecision(False, 2, 0, retry_after=10.0)


@pytest.mark.parametrize(
    "capacity, refill, cost", [(5, 0.0, 1), (5, -1.0, 1), (5, 1.0, 6), (5, 1.0, 0)]
)
async def test_impossible_requests_are_a_programming_error(
    simulation: Simulation, capacity: int, refill: float, cost: int
) -> None:
    with pytest.raises(ValueError, match="cannot take"):
        await simulation.limiter.acquire(
            simulation.key, capacity=capacity, refill_per_s=refill, cost=cost
        )


@pytest.mark.redis
@skip_without_redis
@pytest.mark.parametrize("seed", range(5))
async def test_random_sequences_get_identical_decisions(
    seed: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = random.Random(seed)
    memory = memory_simulation()
    limits = [
        {"capacity": rng.randint(3, 20), "refill_per_s": rng.randint(1, 12) / 60} for _ in range(4)
    ]
    outcomes = {True: 0, False: 0}
    now_us = START_US
    async with redis_simulation(monkeypatch) as redis:
        for _ in range(1000):
            # Mostly small steps, some long gaps, some steps back.
            now_us += rng.choice([0, 1, rng.randrange(4_000_000), rng.randrange(20_000_000)])
            now_us -= rng.choice([0] * 19 + [rng.randrange(20_000_000)])
            await memory.set_clock(now_us)
            await redis.set_clock(now_us)
            bucket = rng.randrange(len(limits))
            cost = rng.randint(1, 3)
            expected, actual = [
                await side.limiter.acquire(f"{side.key}:{bucket}", cost=cost, **limits[bucket])
                for side in (memory, redis)
            ]
            assert actual == expected
            outcomes[actual.allowed] += 1
    assert min(outcomes.values()) > 100, f"one-sided sequence: {outcomes}"


# --- only the shared bucket -----------------------------------------------------------------


@pytest.fixture
async def shared() -> AsyncIterator[tuple[Redis, str]]:
    async with redis_namespace() as namespace:
        yield namespace


CAPACITY = 50
ATTEMPTS = 400
GATEWAYS = 8
# One token every 10,000 s: nothing refills while a test runs, so the right answer is exact.
NO_REFILL = 0.0001


class NaiveRateLimiter:
    """The script's arithmetic as separate GET and SET commands. Kept to show why Lua is needed."""

    def __init__(self, redis: Redis) -> None:
        self._redis = redis

    async def acquire(
        self, key: str, *, capacity: int, refill_per_s: float, cost: int = 1
    ) -> RateDecision:
        interval = round(1_000_000 / refill_per_s)
        seconds, micros = await self._redis.time()
        now = seconds * 1_000_000 + micros
        debt = max(int(await self._redis.get(key) or now) - now, 0) + cost * interval
        if debt > capacity * interval:
            return RateDecision(False, capacity, 0)
        await self._redis.set(key, now + debt)
        return RateDecision(True, capacity, capacity - debt // interval)


async def admitted_under_load(make: Callable[[Redis], RateLimiter], key: str) -> int:
    """Fires ATTEMPTS simultaneous acquires on one key from GATEWAYS separate connection pools."""
    async with AsyncExitStack() as stack:
        limiters: Sequence[RateLimiter] = [
            make(await stack.enter_async_context(connect_redis(REDIS_URL))) for _ in range(GATEWAYS)
        ]
        decisions = await asyncio.gather(
            *(
                limiters[i % GATEWAYS].acquire(key, capacity=CAPACITY, refill_per_s=NO_REFILL)
                for i in range(ATTEMPTS)
            )
        )
    return sum(decision.allowed for decision in decisions)


@pytest.mark.redis
@skip_without_redis
class TestSharedBucket:
    async def test_concurrent_gateways_admit_exactly_the_capacity(
        self, shared: tuple[Redis, str], caplog: pytest.LogCaptureFixture
    ) -> None:
        def make(redis: Redis) -> RateLimiter:
            return RedisRateLimiter(redis, timeout_s=TIMEOUT_S)

        assert await admitted_under_load(make, shared[1]) == CAPACITY
        assert not caplog.records, "a limiter failed open"

    async def test_read_then_write_admits_too_many_under_the_same_load(
        self, shared: tuple[Redis, str]
    ) -> None:
        admitted = await admitted_under_load(NaiveRateLimiter, shared[1])
        print(f"read-then-write admitted {admitted} of {ATTEMPTS}, capacity {CAPACITY}")
        assert admitted > CAPACITY

    async def test_more_callers_than_connections_wait_instead_of_failing_open(
        self, shared: tuple[Redis, str], caplog: pytest.LogCaptureFixture
    ) -> None:
        redis, key = shared
        limiter = RedisRateLimiter(redis, timeout_s=TIMEOUT_S)
        decisions = await asyncio.gather(
            *(limiter.acquire(key, capacity=CAPACITY, refill_per_s=NO_REFILL) for _ in range(500))
        )
        assert sum(decision.allowed for decision in decisions) == CAPACITY
        assert not caplog.records

    async def test_the_bucket_uses_the_servers_clock(
        self, shared: tuple[Redis, str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        redis, key = shared
        real_time = time.time
        monkeypatch.setattr(time, "time", lambda: real_time() + 3600)

        async def server_us() -> int:
            seconds, micros = await redis.time()
            return int(seconds * 1_000_000 + micros)

        before = await server_us()
        await RedisRateLimiter(redis, timeout_s=TIMEOUT_S).acquire(
            key, capacity=5, refill_per_s=0.1
        )
        after = await server_us()
        full_at = int(await redis.get(f"llmgate:rate:{key}"))
        assert before <= full_at - 10_000_000 <= after

    async def test_idle_keys_expire_once_the_bucket_is_full(
        self, shared: tuple[Redis, str]
    ) -> None:
        redis, key = shared
        limiter = RedisRateLimiter(redis, timeout_s=TIMEOUT_S)
        await limiter.acquire(key, capacity=5, refill_per_s=0.01, cost=3)
        assert 200_000 < await redis.pttl(f"llmgate:rate:{key}") <= 300_000

        await limiter.acquire(f"{key}:fast", capacity=5, refill_per_s=100)
        await asyncio.sleep(0.04)  # one token refills in 10 ms
        assert not await redis.exists(f"llmgate:rate:{key}:fast")

    async def test_a_script_the_server_does_not_have_is_loaded_once(
        self, shared: tuple[Redis, str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Text the server has never seen gives the same NOSCRIPT reply as a flushed cache, without
        # flushing the scripts of everyone else on this server.
        redis, key = shared
        monkeypatch.setattr(token_bucket, "ACQUIRE_LUA", f"{ACQUIRE_LUA}-- {key}")
        loads = 0
        real_load = redis.script_load

        async def counting_load(script: str) -> str:
            nonlocal loads
            loads += 1
            return str(await real_load(script))

        monkeypatch.setattr(redis, "script_load", counting_load)
        limiter = RedisRateLimiter(redis, timeout_s=TIMEOUT_S)
        remaining = [
            (await limiter.acquire(key, capacity=5, refill_per_s=NO_REFILL)).remaining
            for _ in range(3)
        ]
        assert remaining == [4, 3, 2]
        assert loads == 1

    async def test_a_late_reply_is_never_read_as_the_answer_to_the_next_call(
        self, shared: tuple[Redis, str]
    ) -> None:
        key = shared[1]
        async with stallable_proxy() as (url, flowing), connect_redis(url) as redis:
            patient = RedisRateLimiter(redis, timeout_s=TIMEOUT_S)
            hasty = RedisRateLimiter(redis, timeout_s=0.04)
            assert (await patient.acquire(key, capacity=9, refill_per_s=NO_REFILL)).remaining == 8

            flowing.clear()
            timed_out = await hasty.acquire(key, capacity=9, refill_per_s=NO_REFILL)
            assert timed_out == RateDecision(True, 9, 9)

            flowing.set()
            other = await patient.acquire(f"{key}:b", capacity=5, refill_per_s=NO_REFILL)
            assert other == RateDecision(True, 5, 4)


@asynccontextmanager
async def stallable_proxy() -> AsyncIterator[tuple[str, asyncio.Event]]:
    """Forwards to the test Redis, holding replies back while the event is cleared."""
    flowing = asyncio.Event()
    flowing.set()
    target = urlsplit(REDIS_URL)

    async def pump(
        reader: asyncio.StreamReader, writer: asyncio.StreamWriter, gate: asyncio.Event | None
    ) -> None:
        while data := await reader.read(65_536):
            if gate:
                await gate.wait()
            writer.write(data)
            await writer.drain()
        writer.close()

    async def forward(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        upstream_reader, upstream_writer = await asyncio.open_connection(
            target.hostname, target.port
        )
        await asyncio.gather(
            pump(reader, upstream_writer, None),
            pump(upstream_reader, writer, flowing),
            return_exceptions=True,
        )

    server = await asyncio.start_server(forward, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    try:
        yield f"redis://127.0.0.1:{port}{target.path}", flowing
    finally:
        flowing.set()
        server.close()
