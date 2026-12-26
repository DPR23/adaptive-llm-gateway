"""One Postgres row per request, written in batches by a background task.

Holds everything needed to analyse cost and routing later, and no prompt or answer text. To retrain
the router, join quality labels collected elsewhere on ``request_id``.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections import deque
from collections.abc import Callable
from dataclasses import asdict
from datetime import UTC, datetime
from itertools import islice
from typing import Any

import asyncpg

from llmgate.types import RequestRecord

logger = logging.getLogger(__name__)

# The key leads with request_id for lookups, and includes created_at in case a caller reuses an id.
# Attempts are JSON because they are only ever read together with their request.
_SCHEMA = """
CREATE TABLE IF NOT EXISTS request_log (
    request_id             text NOT NULL,
    created_at             timestamptz NOT NULL,
    tenant                 text NOT NULL,
    requested_model        text NOT NULL,
    status                 integer NOT NULL,
    error_code             text,
    stream                 boolean NOT NULL,
    cache                  text NOT NULL,
    cache_similarity       double precision,
    model                  text,
    provider               text,
    route_policy           text,
    route_arm              text,
    route_tier             text,
    route_score            double precision,
    route_threshold        double precision,
    route_reason           text,
    prompt_tokens          integer NOT NULL,
    completion_tokens      integer NOT NULL,
    cost_nanousd           bigint NOT NULL,
    baseline_cost_nanousd  bigint NOT NULL,
    latency_s              double precision NOT NULL,
    ttft_s                 double precision,
    overhead_s             double precision NOT NULL,
    attempts               jsonb NOT NULL,
    PRIMARY KEY (request_id, created_at)
);
CREATE INDEX IF NOT EXISTS request_log_created_at ON request_log (created_at);
"""

# A batch whose commit was never confirmed is sent again, so inserting must be idempotent.
_INSERT = f"""
INSERT INTO request_log VALUES ({", ".join(f"${i}" for i in range(1, 26))})
ON CONFLICT DO NOTHING
"""

# Any fixed number: replicas that start together must not create the table at the same time.
_SETUP_LOCK = 7_265_001
_MAX_TEXT = 200


class RequestLog:
    """Loses records rather than slowing or failing a request; every loss is counted."""

    def __init__(
        self,
        pool: asyncpg.Pool,
        *,
        queue_size: int = 10_000,
        batch_size: int = 200,
        flush_interval_s: float = 1.0,
        max_attempts: int = 5,
        backoff_base_s: float = 0.5,
        write_timeout_s: float = 10.0,
        on_drop: Callable[[int], None] | None = None,
    ) -> None:
        self._pool = pool
        self._queue_size = queue_size
        self._batch_size = batch_size
        self._flush_interval_s = flush_interval_s
        self._max_attempts = max_attempts
        self._backoff_base_s = backoff_base_s
        self._write_timeout_s = write_timeout_s
        self._on_drop = on_drop
        self._queue: deque[tuple[Any, ...]] = deque()
        self._closing = asyncio.Event()
        self._writer: asyncio.Task[None] | None = None
        self.dropped = 0

    async def setup(self) -> None:
        async with self._pool.acquire() as connection, connection.transaction():
            await connection.execute("SELECT pg_advisory_xact_lock($1)", _SETUP_LOCK)
            await connection.execute(_SCHEMA)
        self._writer = asyncio.create_task(self._run(), name="request-log-writer")

    def submit(self, record: RequestRecord) -> None:
        """Never blocks and never raises."""
        if self._closing.is_set() or len(self._queue) >= self._queue_size:
            self._drop(1)
            return
        try:
            # Converted now: the caller may go on mutating the record.
            self._queue.append(_to_row(record))
        except Exception:
            logger.exception("could not convert a request record")
            self._drop(1)

    async def aclose(self, timeout_s: float = 10.0) -> None:
        """Write what is queued, but do not let a dead database hold up shutdown."""
        self._closing.set()
        if self._writer is not None:
            # Not wait_for: that also waits for the cancelled writer to clean up, and handing its
            # connection back to the pool waits for a server that may never answer. The pool is
            # closed next, which breaks that connection.
            await asyncio.wait({self._writer}, timeout=timeout_s)
            self._writer.cancel()
        if self._queue:
            self._drop(len(self._queue))
            self._queue.clear()

    async def _run(self) -> None:
        while True:
            await self._pause(self._flush_interval_s)
            while self._queue:
                await self._write_batch()
            # Checked last: a log closed right after its first record still has to write it.
            if self._closing.is_set():
                return

    async def _pause(self, seconds: float) -> None:
        """Sleep, but wake at once when closing."""
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self._closing.wait(), seconds)

    async def _write_batch(self) -> None:
        # Rows leave the queue only once settled, so a cancelled writer still knows what it lost.
        batch = list(islice(self._queue, self._batch_size))
        for attempt in range(1, self._max_attempts + 1):
            try:
                await self._insert(batch)
                break
            except Exception as error:
                logger.warning("request log write %d failed: %r", attempt, error)
            if attempt < self._max_attempts:
                await self._pause(self._backoff_base_s * 2 ** (attempt - 1))
        else:
            self._drop(len(batch))
        for _ in batch:
            self._queue.popleft()

    async def _insert(self, batch: list[tuple[Any, ...]]) -> None:
        # The timeout given to acquire() also bounds the release. Without it, a network that
        # swallows packets would hold the writer until TCP gives up, many minutes later.
        async with self._pool.acquire(timeout=self._write_timeout_s) as connection:
            await connection.executemany(_INSERT, batch, timeout=self._write_timeout_s)

    def _drop(self, count: int) -> None:
        self.dropped += count
        if self._on_drop is not None:
            self._on_drop(count)


def _to_row(record: RequestRecord) -> tuple[Any, ...]:
    route = record.route
    return (
        _clean(record.request_id),
        datetime.fromtimestamp(record.created_at, UTC),
        _clean(record.tenant),
        _clean(record.requested_model),
        record.status,
        record.error_code,
        record.stream,
        record.cache.value,
        record.cache_similarity,
        record.model,
        record.provider,
        route.policy if route else None,
        route.arm if route else None,
        route.tier.value if route else None,
        route.score if route else None,
        route.threshold if route else None,
        route.reason if route else None,
        record.usage.prompt_tokens,
        record.usage.completion_tokens,
        record.cost_nanousd,
        record.baseline_cost_nanousd,
        record.latency_s,
        record.ttft_s,
        record.overhead_s,
        json.dumps([asdict(attempt) for attempt in record.attempts]),
    )


def _clean(text: str) -> str:
    """Client-supplied text may be huge, or hold characters that Postgres refuses."""
    return text[:_MAX_TEXT].replace("\x00", "").encode("utf-8", "replace").decode()
