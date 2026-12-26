"""How this package talks to Redis: bounded waits, no blind retries, no failure reaches a client."""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections.abc import Awaitable, Callable
from typing import TypeVar

from redis.asyncio import BlockingConnectionPool, Redis
from redis.asyncio.retry import Retry
from redis.backoff import NoBackoff
from redis.exceptions import RedisError

logger = logging.getLogger(__name__)
T = TypeVar("T")

# Upper bound on what an unreachable Redis adds to each call.
DEFAULT_TIMEOUT_S = 0.25


def connect_redis(url: str) -> Redis:
    """A client the limiter and the budget store can share. The caller must ``aclose()`` it."""
    pool = BlockingConnectionPool.from_url(
        url,
        max_connections=50,
        # The default pool raises when every connection is busy. The limiter would fail open on
        # that error, switching itself off at peak load, so callers wait for a connection instead.
        timeout=None,
        # Taking a token and adding spend are not idempotent: if only the reply was lost, a retry
        # would charge twice.
        retry=Retry(NoBackoff(), 0),
    )
    return Redis.from_pool(pool)


class FailOpen:
    """Runs Redis calls under a deadline and returns a fallback, with a log line, when they fail."""

    def __init__(
        self,
        consequence: str,
        *,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        log_interval_s: float = 10.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._consequence = consequence
        self._timeout_s = timeout_s
        self._log_interval_s = log_interval_s
        self._clock = clock
        self._next_log_at = -math.inf
        self._failures = 0

    async def run(self, operation: Awaitable[T], fallback: T) -> T:
        try:
            async with asyncio.timeout(self._timeout_s):
                return await operation
        except (RedisError, OSError) as exc:  # the deadline's TimeoutError is an OSError
            self._log(exc)
            return fallback

    def _log(self, exc: Exception) -> None:
        # An outage fails every request; one line per request would bury the rest of the log.
        self._failures += 1
        now = self._clock()
        if now < self._next_log_at:
            return
        logger.warning(
            "Redis call failed, %s (%d failures since the last report): %s: %s",
            self._consequence,
            self._failures,
            type(exc).__name__,
            exc,
        )
        self._failures = 0
        self._next_log_at = now + self._log_interval_s
