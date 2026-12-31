"""Builds the application: components are created at startup and closed, in reverse, at shutdown."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Mapping
from contextlib import AsyncExitStack, asynccontextmanager
from http import HTTPStatus

import asyncpg
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from redis.asyncio import Redis
from starlette.exceptions import HTTPException

from llmgate.api import demo
from llmgate.api.routes import Gateway, router
from llmgate.api.wire import error_response
from llmgate.cache.memory import MemoryResponseCache
from llmgate.cache.postgres import PostgresResponseCache
from llmgate.config import GatewayConfig
from llmgate.embeddings.hashing import HashEmbedder
from llmgate.embeddings.minilm import MiniLMEmbedder
from llmgate.errors import GatewayError
from llmgate.interfaces import (
    BudgetStore,
    Embedder,
    Provider,
    RateLimiter,
    ResponseCache,
    RoutingPolicy,
)
from llmgate.limits.auth import Authenticator
from llmgate.limits.budget import MemoryBudgetStore, RedisBudgetStore
from llmgate.limits.redis_client import connect_redis
from llmgate.limits.token_bucket import MemoryRateLimiter, RedisRateLimiter
from llmgate.observability.metrics import PrometheusTelemetry
from llmgate.observability.request_log import RequestLog
from llmgate.pipeline import Pipeline
from llmgate.providers.registry import build_providers
from llmgate.resilience.executor import Executor
from llmgate.routing.drift import DriftMonitor
from llmgate.routing.model import RouterModel
from llmgate.routing.policies import build_policy
from llmgate.types import RequestRecord

logger = logging.getLogger(__name__)


def create_app(
    cfg: GatewayConfig,
    *,
    providers: Mapping[str, Provider] | None = None,
    embedder: Embedder | None = None,
    policy: RoutingPolicy | None = None,
    telemetry: PrometheusTelemetry | None = None,
    cache: ResponseCache | None = None,
    limiter: RateLimiter | None = None,
    budgets: BudgetStore | None = None,
) -> FastAPI:
    """An override replaces the component the config asks for. Its owner is the caller, so the app
    does not close it."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Bad settings and unreachable stores stop the startup, where a deployment notices them.
        # Once running, the same stores may fail without failing any request.
        async with AsyncExitStack() as closing:
            metrics = telemetry if telemetry is not None else PrometheusTelemetry()
            vectors = embedder if embedder is not None else _build_embedder(cfg)

            upstreams = providers
            if upstreams is None:
                upstreams = build_providers(cfg)
                for provider in upstreams.values():
                    closing.push_async_callback(provider.aclose)
            executor = Executor(cfg, upstreams, metrics)

            redis: Redis | None = None
            if cfg.redis_url is not None:
                redis = connect_redis(cfg.redis_url)
                closing.push_async_callback(redis.aclose)
            pool: asyncpg.Pool | None = None
            if cfg.postgres_dsn is not None:
                pool = await asyncpg.create_pool(cfg.postgres_dsn, min_size=1)
                closing.push_async_callback(_close_pool, pool)

            route, drift = policy, None
            if route is None:
                model = None
                if cfg.routing.policy == "learned":
                    model = RouterModel.load(cfg.routing.artifact)
                    drift = DriftMonitor(_reference_scores(model))
                route = build_policy(cfg.routing, vectors, model)

            request_log: RequestLog | None = None
            if cfg.request_log and pool is not None:
                request_log = RequestLog(pool, on_drop=metrics.request_log_dropped)
                await request_log.setup()
                closing.push_async_callback(request_log.aclose)

            def on_record(record: RequestRecord) -> None:
                if drift is not None and record.route and record.route.score is not None:
                    drift.observe(record.route.score)
                # Strangers are counted in the metrics but not logged, or anyone who can reach
                # the port could fill the database.
                if request_log is not None and record.tenant:
                    request_log.submit(record)

            pipeline = Pipeline(
                cfg,
                executor=executor,
                embedder=vectors,
                policy=route,
                limiter=limiter if limiter is not None else _build_limiter(redis),
                budgets=budgets if budgets is not None else _build_budgets(redis),
                cache=cache if cache is not None else await _build_cache(cfg, vectors, pool),
                telemetry=metrics,
                on_record=on_record,
            )
            # Pushed last so that it runs first: pending writes still need the stores.
            closing.push_async_callback(pipeline.drain)
            app.state.gateway = Gateway(cfg, Authenticator(cfg), pipeline, executor, metrics, drift)
            yield

    # No generated docs: the body is parsed by hand, so they would show an endpoint without one.
    app = FastAPI(title="llmgate", lifespan=lifespan, openapi_url=None)
    app.include_router(router)
    if cfg.demo_page:
        app.include_router(demo.router)
    app.add_exception_handler(HTTPException, _http_error)
    app.add_exception_handler(GatewayError, _any_error)
    app.add_exception_handler(Exception, _any_error)
    return app


async def _http_error(request: Request, error: Exception) -> JSONResponse:
    """Unknown paths and wrong methods get the same envelope as every other error."""
    assert isinstance(error, HTTPException)
    wrapped = GatewayError(error.detail)
    wrapped.http_status = error.status_code
    wrapped.code = HTTPStatus(error.status_code).name.lower()
    return error_response(wrapped, error.headers)


async def _any_error(request: Request, error: Exception) -> JSONResponse:
    return error_response(error)


async def _close_pool(pool: asyncpg.Pool) -> None:
    # A polite close waits for the server to answer on every connection. If the network swallows
    # packets that never happens, so after a second the connections are dropped instead.
    try:
        await asyncio.wait_for(pool.close(), 1.0)
    except TimeoutError:
        logger.warning("Postgres did not answer at shutdown; its connections were dropped")


def _build_embedder(cfg: GatewayConfig) -> Embedder:
    return HashEmbedder() if cfg.embedder == "hash" else MiniLMEmbedder()


def _build_limiter(redis: Redis | None) -> RateLimiter:
    return MemoryRateLimiter() if redis is None else RedisRateLimiter(redis)


def _build_budgets(redis: Redis | None) -> BudgetStore:
    return MemoryBudgetStore() if redis is None else RedisBudgetStore(redis)


async def _build_cache(
    cfg: GatewayConfig, embedder: Embedder, pool: asyncpg.Pool | None
) -> ResponseCache | None:
    if not cfg.cache.enabled:
        return None
    if cfg.cache.backend == "memory":
        return MemoryResponseCache(cfg.cache, embedder.version)
    store = PostgresResponseCache(cfg.cache, embedder.version, pool, dim=embedder.dim)
    await store.setup()
    return store


def _reference_scores(model: RouterModel) -> list[float]:
    """The router's held-out scores, rebuilt from the histogram that the artifact keeps of them."""
    # Each score sits on the lower edge of its bin. The drift monitor cuts at observed values, so
    # its bins then line up with the histogram's; midpoints would show drift where there is none.
    # The sample has its true size, because the monitor's noise floor depends on it.
    histogram = model.reference_histogram
    return [
        index / len(histogram)
        for index, share in enumerate(histogram)
        for _ in range(round(share * model.reference_size))
    ]
