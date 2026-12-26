"""Spend per tenant per UTC day, in integer nano-dollars.

The budget is a soft limit. The cost of an answer is known only after it was generated, so requests
already in flight when the budget runs out still complete and are charged.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from datetime import UTC, datetime

from redis.asyncio import Redis

from llmgate.limits.redis_client import DEFAULT_TIMEOUT_S, FailOpen

# Longer than a day so that a key outlives its own day even if a replica's clock is behind.
_KEY_TTL_S = 2 * 24 * 3600


def _utc_day(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, UTC).date().isoformat()


class MemoryBudgetStore:
    """Correct for one process only, and forgets the spend when it restarts."""

    def __init__(self, *, clock: Callable[[], float] = time.time) -> None:
        self._clock = clock
        self._day = ""
        self._spent: dict[str, int] = {}

    async def spent_nanousd(self, tenant: str) -> int:
        return self._today().get(tenant, 0)

    async def add_nanousd(self, tenant: str, amount: int) -> int:
        spent = self._today()
        spent[tenant] = spent.get(tenant, 0) + amount
        return spent[tenant]

    def _today(self) -> dict[str, int]:
        day = _utc_day(self._clock())
        if day != self._day:
            self._day, self._spent = day, {}
        return self._spent


class RedisBudgetStore:
    """Shared across replicas. While Redis is down, spend reads as zero and charges are lost."""

    def __init__(
        self,
        redis: Redis,
        *,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._redis = redis
        self._clock = clock
        self._fail_open = FailOpen("budgets are not enforced", timeout_s=timeout_s)

    async def spent_nanousd(self, tenant: str) -> int:
        return await self._fail_open.run(self._read(self._key(tenant)), fallback=0)

    async def add_nanousd(self, tenant: str, amount: int) -> int:
        return await self._fail_open.run(self._add(self._key(tenant), amount), fallback=amount)

    def _key(self, tenant: str) -> str:
        return f"llmgate:budget:{tenant}:{_utc_day(self._clock())}"

    async def _read(self, key: str) -> int:
        return int(await self._redis.get(key) or 0)

    async def _add(self, key: str, amount: int) -> int:
        # INCRBY is 64-bit integer arithmetic inside Redis. A Lua script would go through doubles,
        # which stop being exact above 2**53. MULTI ensures no key is left without an expiry.
        async with self._redis.pipeline(transaction=True) as pipe:
            pipe.incrby(key, amount)
            pipe.expire(key, _KEY_TTL_S)
            total, _ = await pipe.execute()
        return int(total)
