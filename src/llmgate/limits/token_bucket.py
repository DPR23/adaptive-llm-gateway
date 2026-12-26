"""Token bucket rate limiting, in process or shared through Redis.

A bucket is stored as one integer: the time at which it will be full again. The number of missing
tokens is ``(full_at - now) / interval``, so a separate token count would be redundant. (This form
is also known as GCRA.) Times are integer microseconds, which Python and Lua both represent exactly,
so the two implementations cannot disagree through rounding.
"""

from __future__ import annotations

import time
from collections.abc import Callable

from redis.asyncio import Redis

from llmgate.interfaces import RateDecision
from llmgate.limits.redis_client import DEFAULT_TIMEOUT_S, FailOpen

_US_PER_S = 1_000_000

# The script runs atomically, so no other request can read the bucket between its GET and its SET.
# TIME is the Redis server's clock: gateways with skewed clocks still agree on one bucket.
# string.format is needed because Lua's own number formatting keeps only 14 digits.
ACQUIRE_LUA = """
local interval = tonumber(ARGV[1])
local empty = tonumber(ARGV[2]) * interval
local price = tonumber(ARGV[3]) * interval
local time = redis.call('TIME')
local now = time[1] * 1000000 + time[2]

local full_at = tonumber(redis.call('GET', KEYS[1]) or now)
local debt = math.min(math.max(full_at - now, 0), empty)
local wait = debt + price - empty
if wait > 0 then
  return {0, math.floor((empty - debt) / interval), wait}
end
debt = debt + price
redis.call('SET', KEYS[1], string.format('%.0f', now + debt), 'PX', math.ceil(debt / 1000))
return {1, math.floor((empty - debt) / interval), 0}
"""


def _refill_interval_us(capacity: int, refill_per_s: float, cost: int) -> int:
    """Microseconds needed to refill one token."""
    if refill_per_s <= 0 or not 1 <= cost <= capacity:
        raise ValueError(f"cannot take {cost} of {capacity} tokens refilled at {refill_per_s}/s")
    return max(1, round(_US_PER_S / refill_per_s))


class MemoryRateLimiter:
    """Correct for one process only. Needs no lock because acquire never awaits."""

    def __init__(self, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._full_at: dict[str, int] = {}
        self._evict_at_size = 1024

    async def acquire(
        self, key: str, *, capacity: int, refill_per_s: float, cost: int = 1
    ) -> RateDecision:
        interval = _refill_interval_us(capacity, refill_per_s, cost)
        empty = capacity * interval
        price = cost * interval
        now = round(self._clock() * _US_PER_S)

        # Capping the debt at an empty bucket keeps waits bounded if the limits change or the
        # clock steps back.
        debt = min(max(self._full_at.get(key, now) - now, 0), empty)
        wait = debt + price - empty
        if wait > 0:
            return RateDecision(False, capacity, (empty - debt) // interval, wait / _US_PER_S)
        debt += price
        self._full_at[key] = now + debt
        self._evict_idle(now)
        return RateDecision(True, capacity, (empty - debt) // interval)

    def _evict_idle(self, now: int) -> None:
        """Forgetting a full bucket loses nothing: a new key starts with a full bucket too."""
        if len(self._full_at) < self._evict_at_size:
            return
        self._full_at = {key: full_at for key, full_at in self._full_at.items() if full_at > now}
        # Waiting for the size to double makes the cost of the scans constant per request.
        self._evict_at_size = max(1024, 2 * len(self._full_at))


class RedisRateLimiter:
    """One bucket per key across every gateway replica. Admits everything while Redis is down."""

    def __init__(self, redis: Redis, *, timeout_s: float = DEFAULT_TIMEOUT_S) -> None:
        # Sent by hash; on NOSCRIPT (first use, or a flushed script cache) redis-py loads it and
        # repeats the call.
        self._script = redis.register_script(ACQUIRE_LUA)
        self._fail_open = FailOpen("requests are not rate limited", timeout_s=timeout_s)

    async def acquire(
        self, key: str, *, capacity: int, refill_per_s: float, cost: int = 1
    ) -> RateDecision:
        interval = _refill_interval_us(capacity, refill_per_s, cost)
        allowed, remaining, wait = await self._fail_open.run(
            self._script(keys=[f"llmgate:rate:{key}"], args=[interval, capacity, cost]),
            fallback=(1, capacity, 0),
        )
        return RateDecision(bool(allowed), capacity, remaining, wait / _US_PER_S)
