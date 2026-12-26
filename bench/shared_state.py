"""What it costs per request to keep limits, cache and log outside the process."""

from __future__ import annotations

import asyncio
import os
import uuid
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import asyncpg
import numpy as np
from redis import Redis

from bench.questions import Questions, cycle
from bench.stack import Floats, gateway, gateway_config, load, poisson, upstream
from bench.stats import LagWatch, show, spread, table

REDIS_URL = os.environ.get("LLMGATE_TEST_REDIS_URL")
POSTGRES_DSN = os.environ.get("LLMGATE_TEST_POSTGRES_DSN")
LOCAL = "in process"
MISS_RATE, EXACT_RATE = 20, 200
_COLUMNS = (
    ("p50 ms", "p50_ms"),
    ("p95 ms", "p95_ms"),
    ("added per request ms", "median_added_ms"),
    ("cache lookup ms", "cache_lookup_ms"),
    ("gateway CPU ms", "cpu_ms"),
    # Postgres is not pinned, so it may take a moment of the generator's core.
    ("generator lag p99 ms", "generator_lag_p99_ms"),
)


@contextmanager
def _backends() -> Iterator[dict[str, dict[str, Any]]]:
    """The configs to compare. Whatever they write is removed afterwards."""
    schema = f"bench_{uuid.uuid4().hex[:8]}"
    limits = {"redis_url": REDIS_URL}
    everything = limits | {
        # "public" is where the vector extension lives.
        "postgres_dsn": f"{POSTGRES_DSN}?search_path={schema},public",
        "cache": {"backend": "postgres"},
    }
    asyncio.run(_sql(f"CREATE SCHEMA {schema}"))
    try:
        yield {LOCAL: {}, "Redis": limits, "Redis + Postgres": everything}
    finally:
        asyncio.run(_sql(f"DROP SCHEMA {schema} CASCADE"))
        with Redis.from_url(REDIS_URL) as redis:
            if keys := list(redis.scan_iter("llmgate:*:bench-*")):
                redis.delete(*keys)


async def _sql(statement: str) -> None:
    connection = await asyncpg.connect(POSTGRES_DSN)
    try:
        await connection.execute(statement)
    finally:
        await connection.close()


def run(repeats: int, quick: bool, lag: LagWatch) -> dict[str, Any] | None:
    if not (REDIS_URL and POSTGRES_DSN):
        print("Skipped: set LLMGATE_TEST_REDIS_URL and LLMGATE_TEST_POSTGRES_DSN to measure it.\n")
        return None
    measured: defaultdict[tuple[str, str], list[dict[str, float | None]]] = defaultdict(list)
    with _backends() as backends, upstream() as up:
        for repeat in range(repeats):
            local: dict[str, Floats] = {}
            for backend, changes in backends.items():
                config = gateway_config(up, **changes)
                # Every backend gets the same questions at the same moments, so requests can be
                # compared one by one. That removes the differences between questions, which are
                # larger than the effect.
                misses = poisson(MISS_RATE, 3 if quick else 6, seed=repeat)
                hits = poisson(EXACT_RATE, 1 if quick else 3, seed=repeat)
                questions = Questions(repeat).take(len(misses))
                with gateway(config) as gw:
                    for kind, arrivals, asked in (
                        ("miss", misses, questions),
                        ("exact", hits, cycle(questions, len(hits))),
                    ):
                        cpu = sum(gw.cpu().values())
                        run = lag(load(gw.port, arrivals, asked))
                        cpu = (sum(gw.cpu().values()) - cpu) / len(arrivals) * 1000
                        assert run.ok.all()
                        lookups = gw.metric("llmgate_cache_lookup_seconds_count", outcome=kind)
                        lookup_s = gw.metric("llmgate_cache_lookup_seconds_sum", outcome=kind)
                        added = run.latency - local.setdefault(kind, run.latency)
                        p50, p95 = np.percentile(run.latency, [50, 95]) * 1000
                        measured[kind, backend].append(
                            {
                                "p50_ms": float(p50),
                                "p95_ms": float(p95),
                                "median_added_ms": float(np.median(added)) * 1000,
                                "cpu_ms": cpu,
                                "cache_lookup_ms": lookup_s / lookups * 1000,
                                "generator_lag_p99_ms": float(np.percentile(run.lag, 99)) * 1000,
                            }
                        )
    rows = [
        {"kind": kind, "backend": backend, **spread(values)}
        for (kind, backend), values in sorted(measured.items())
    ]
    print(f"State outside the process, at {MISS_RATE} misses or {EXACT_RATE} hits per second")
    table(
        ["kind", "state in", *(name for name, _ in _COLUMNS)],
        [
            [row["kind"], row["backend"], *(show(row[key], 2) for _, key in _COLUMNS)]
            for row in rows
        ],
    )
    return {"rows": rows, "miss_rate_per_s": MISS_RATE, "exact_rate_per_s": EXACT_RATE}
