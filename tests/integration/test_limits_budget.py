"""One suite for both budget stores, then what only the shared one has to guarantee."""

import asyncio
import os
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

import pytest
from redis.asyncio import Redis

from llmgate.interfaces import BudgetStore
from llmgate.limits.budget import MemoryBudgetStore, RedisBudgetStore
from llmgate.limits.redis_client import connect_redis

REDIS_URL = os.environ.get("LLMGATE_TEST_REDIS_URL", "")
skip_without_redis = pytest.mark.skipif(not REDIS_URL, reason="LLMGATE_TEST_REDIS_URL is not set")
BACKENDS = ["memory", pytest.param("redis", marks=[pytest.mark.redis, skip_without_redis])]
TIMEOUT_S = 10.0
MIDNIGHT = 1_800_057_600.0  # 2027-01-16T00:00:00Z


@dataclass
class Clock:
    now: float = MIDNIGHT + 12 * 3600

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> Clock:
    return Clock()


@asynccontextmanager
async def redis_namespace() -> AsyncIterator[tuple[Redis, str]]:
    """A client, and a tenant no other run uses whose keys are deleted afterwards."""
    tenant = f"test-{uuid.uuid4().hex}"
    async with connect_redis(REDIS_URL) as client:
        try:
            yield client, tenant
        finally:
            async for leftover in client.scan_iter(match=f"*{tenant}*"):
                await client.delete(leftover)


@pytest.fixture(params=BACKENDS)
async def account(
    request: pytest.FixtureRequest, clock: Clock
) -> AsyncIterator[tuple[BudgetStore, str]]:
    """A store and a tenant with no spend."""
    if request.param == "memory":
        yield MemoryBudgetStore(clock=clock), "t"
    else:
        async with redis_namespace() as (redis, tenant):
            yield RedisBudgetStore(redis, timeout_s=TIMEOUT_S, clock=clock), tenant


async def test_spend_accumulates_per_tenant(account: tuple[BudgetStore, str]) -> None:
    store, tenant = account
    assert await store.spent_nanousd(tenant) == 0
    assert await store.add_nanousd(tenant, 1_500) == 1_500
    assert await store.add_nanousd(tenant, 7) == 1_507
    assert await store.spent_nanousd(tenant) == 1_507
    assert await store.spent_nanousd(f"{tenant}-other") == 0


async def test_spend_resets_at_utc_midnight(account: tuple[BudgetStore, str], clock: Clock) -> None:
    store, tenant = account
    clock.now = MIDNIGHT - 0.001
    await store.add_nanousd(tenant, 5)
    assert await store.spent_nanousd(tenant) == 5
    clock.now = MIDNIGHT
    assert await store.spent_nanousd(tenant) == 0
    assert await store.add_nanousd(tenant, 3) == 3


async def test_amounts_a_double_cannot_hold_stay_exact(account: tuple[BudgetStore, str]) -> None:
    store, tenant = account
    assert float(2**53 + 1) == 2**53
    await store.add_nanousd(tenant, 2**53)
    assert await store.add_nanousd(tenant, 1) == 2**53 + 1
    assert await store.spent_nanousd(tenant) == 2**53 + 1


@pytest.mark.redis
@skip_without_redis
async def test_concurrent_charges_from_several_gateways_are_all_counted(clock: Clock) -> None:
    async with redis_namespace() as (redis, tenant), connect_redis(REDIS_URL) as other:
        stores = [
            RedisBudgetStore(client, timeout_s=TIMEOUT_S, clock=clock) for client in (redis, other)
        ]
        await asyncio.gather(*(stores[i % 2].add_nanousd(tenant, i) for i in range(300)))
        assert await stores[0].spent_nanousd(tenant) == sum(range(300))


@pytest.mark.redis
@skip_without_redis
async def test_keys_expire_after_their_day_is_over(clock: Clock) -> None:
    async with redis_namespace() as (redis, tenant):
        await RedisBudgetStore(redis, timeout_s=TIMEOUT_S, clock=clock).add_nanousd(tenant, 1)
        ttl = await redis.ttl(f"llmgate:budget:{tenant}:2027-01-16")
        assert 24 * 3600 < ttl <= 48 * 3600
