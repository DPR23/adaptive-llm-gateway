"""Two replicas over one Redis and one Postgres must behave like one gateway."""

from __future__ import annotations

import os
import uuid
from collections.abc import AsyncIterator

import asyncpg
import pytest
from redis.asyncio import Redis
from test_api import config, running

from llmgate.config import GatewayConfig

REDIS_URL = os.environ.get("LLMGATE_TEST_REDIS_URL")
POSTGRES_DSN = os.environ.get("LLMGATE_TEST_POSTGRES_DSN")

pytestmark = [
    pytest.mark.redis,
    pytest.mark.postgres,
    pytest.mark.skipif(not (REDIS_URL and POSTGRES_DSN), reason="needs Redis and Postgres"),
]


@pytest.fixture
async def cfg() -> AsyncIterator[GatewayConfig]:
    """A config with a schema and a tenant of its own, both removed afterwards."""
    assert REDIS_URL and POSTGRES_DSN
    name = f"test_api_{uuid.uuid4().hex[:8]}"
    admin = await asyncpg.connect(POSTGRES_DSN)
    await admin.execute(f"CREATE SCHEMA {name}")
    base = config(
        tenant={"burst": 3, "requests_per_minute": 1, "daily_budget_usd": 1},
        redis_url=REDIS_URL,
        # "public" is where the vector extension lives.
        postgres_dsn=f"{POSTGRES_DSN}?search_path={name},public",
        cache={"backend": "postgres"},
    )
    yield base.model_copy(update={"tenants": {name: base.tenants["acme"]}})
    await admin.execute(f"DROP SCHEMA {name} CASCADE")
    await admin.close()
    async with Redis.from_url(REDIS_URL) as redis:
        if keys := [key async for key in redis.scan_iter(f"llmgate:*:{name}*")]:
            await redis.delete(*keys)


async def test_replicas_share_the_cache_the_limits_the_budget_and_the_log(
    cfg: GatewayConfig,
) -> None:
    [tenant] = cfg.tenants
    async with running(cfg) as one, running(cfg) as two:
        first = await one.chat(headers={"x-request-id": "a"})
        await one.app.state.gateway.pipeline.drain()
        second = await two.chat(headers={"x-request-id": "b"})
        third = await two.chat(headers={"x-request-id": "c"}, cache=False)
        fourth = await one.chat(headers={"x-request-id": "d"})
        await two.app.state.gateway.pipeline.drain()
        spent = await one.app.state.gateway.pipeline._budgets.spent_nanousd(tenant)

        del two.http.headers["authorization"]
        assert (await two.chat(headers={"x-request-id": "stranger"})).status_code == 401

    assert [r.headers["x-llmgate-cache"] for r in (first, second, third)] == [
        *("miss", "exact", "bypass")
    ]
    assert second.json()["choices"] == first.json()["choices"]
    assert fourth.status_code == 429

    # Shutting down flushed the log.
    log = await asyncpg.connect(cfg.postgres_dsn)
    rows = await log.fetch("SELECT * FROM request_log ORDER BY request_id")
    await log.close()
    assert [(row["request_id"], row["status"], row["cache"]) for row in rows] == [
        ("a", 200, "miss"),
        ("b", 200, "exact"),
        ("c", 200, "bypass"),
        ("d", 429, "bypass"),
    ]
    assert spent == sum(row["cost_nanousd"] for row in rows) > 0
