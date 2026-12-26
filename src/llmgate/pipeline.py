"""What happens to one chat request, in order. Knows nothing about HTTP.

rate limit -> budget -> exact cache -> embed -> semantic cache -> route -> execute -> store
-> record
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import AsyncGenerator, Callable, Coroutine, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Self

from llmgate.config import GatewayConfig, TenantConfig
from llmgate.errors import (
    BudgetExceeded,
    GatewayError,
    ModelNotFound,
    RateLimitExceeded,
)
from llmgate.interfaces import (
    BudgetStore,
    CacheHit,
    CacheKey,
    Embedder,
    NullTelemetry,
    RateDecision,
    RateLimiter,
    ResponseCache,
    RoutingContext,
    RoutingPolicy,
    Telemetry,
    Vector,
)
from llmgate.resilience.executor import Executor, StreamExecution
from llmgate.tokens import estimate_usage
from llmgate.types import (
    NANOUSD_PER_USD,
    CacheOutcome,
    ChatRequest,
    Completion,
    RequestRecord,
    RouteDecision,
    StreamChunk,
    Tier,
    Usage,
)

logger = logging.getLogger(__name__)


class RequestCancelled(GatewayError):
    """The caller went away before the answer was complete. 499 is nginx's convention for that."""

    http_status = 499
    code = "cancelled"


@dataclass(slots=True)
class Call:
    """One request in progress. Stays readable after a failure, for headers and the record."""

    request: ChatRequest
    limits: TenantConfig
    record: RequestRecord
    started: float
    rate: RateDecision | None = None
    key: CacheKey | None = None
    embedding: Vector | None = None
    # Time spent waiting for others, which is therefore not overhead.
    upstream_s: float = 0.0
    client_s: float = 0.0
    finished: bool = False

    @property
    def answered_from_cache(self) -> bool:
        return self.record.cache in (CacheOutcome.EXACT, CacheOutcome.SEMANTIC)


class Pipeline:
    def __init__(
        self,
        cfg: GatewayConfig,
        *,
        executor: Executor,
        embedder: Embedder,
        policy: RoutingPolicy,
        limiter: RateLimiter,
        budgets: BudgetStore,
        cache: ResponseCache | None = None,
        telemetry: Telemetry | None = None,
        on_record: Callable[[RequestRecord], None] | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._cfg = cfg
        self._executor = executor
        self._embedder = embedder
        self._policy = policy
        self._limiter = limiter
        self._budgets = budgets
        self._cache = cache
        self._telemetry = telemetry or NullTelemetry()
        self._on_record = on_record
        self._clock = clock
        self._baseline = cfg.models[cfg.models_in(Tier.STRONG)[0]]
        # The event loop only keeps weak references to tasks; this set keeps them alive.
        self._background: set[asyncio.Task[Any]] = set()
        self._open_calls = 0
        self._no_open_calls = asyncio.Event()
        self._no_open_calls.set()

    def start(
        self, request: ChatRequest, *, request_id: str, tenant: str, limits: TenantConfig
    ) -> Call:
        record = RequestRecord(
            request_id=request_id,
            tenant=tenant,
            requested_model=request.model,
            stream=request.stream,
            # Only becomes MISS once a lookup happened, so hit ratios count real lookups.
            cache=CacheOutcome.BYPASS,
            created_at=time.time(),
        )
        self._open_calls += 1
        self._no_open_calls.clear()
        return Call(request, limits, record, started=self._clock())

    def reject(self, error: BaseException, *, request_id: str, tenant: str) -> None:
        """Record a request that never became a ``Call``: a bad key or an unreadable body."""
        record = RequestRecord(
            request_id=request_id,
            tenant=tenant,
            requested_model="",
            cache=CacheOutcome.BYPASS,
            created_at=time.time(),
        )
        self._emit(record, error)

    async def handle(self, call: Call) -> Completion | AnswerStream:
        """Answer the request. The caller must ``aclose()`` a returned stream, whatever happens."""
        try:
            await self._admit(call)
            decision, candidates = self._explicit_choice(call.request.model)
            hit = await self._lookup(call)
            if hit is not None:
                return self._answer_from_cache(call, hit)
            if decision is None:
                decision = await self._route(call)
                candidates = self._candidates(decision.tier)
            call.record.route = decision
            return await self._execute(call, candidates)
        except BaseException as error:
            self._finish(call, error)
            raise

    # --- steps ------------------------------------------------------------------------------

    async def _admit(self, call: Call) -> None:
        tenant, limits = call.record.tenant, call.limits
        call.rate = await self._limiter.acquire(
            tenant, capacity=limits.burst, refill_per_s=limits.requests_per_minute / 60
        )
        if not call.rate.allowed:
            raise RateLimitExceeded("rate limit exceeded", retry_after=call.rate.retry_after)
        if limits.daily_budget_usd is not None:
            spent = await self._budgets.spent_nanousd(tenant)
            if spent >= limits.daily_budget_usd * NANOUSD_PER_USD:
                raise BudgetExceeded("daily budget exhausted; it resets at 00:00 UTC")

    def _explicit_choice(self, model: str) -> tuple[RouteDecision | None, list[str]]:
        """A tier or alias named by the client overrides the router; "auto" returns no decision."""
        if model == "auto":
            return None, []
        if model in set(Tier):
            tier = Tier(model)
            return RouteDecision(tier, "explicit", reason="tier requested"), self._candidates(tier)
        if model not in self._cfg.models:
            raise ModelNotFound(f"unknown model {model[:64]!r}; see /v1/models")
        tier = self._cfg.models[model].tier
        # An alias names one model, so another one answering instead would be a wrong answer.
        return RouteDecision(tier, "explicit", reason="model requested"), [model]

    def _candidates(self, tier: Tier) -> list[str]:
        """Models to try, in order."""
        # Weak escalates to strong: that costs more, but the answer is rarely worse. Strong never
        # falls back to weak: the router chose strong because weak is likely wrong, so a fallback
        # would pass an outage off as a normal 200. The client gets a 503 and may ask for "weak".
        strong = self._cfg.models_in(Tier.STRONG)
        return strong if tier is Tier.STRONG else self._cfg.models_in(Tier.WEAK) + strong

    async def _lookup(self, call: Call) -> CacheHit | None:
        if self._cache is None:
            return None
        call.key = self._cache.key_for(call.record.tenant, call.request)
        if call.key is None:
            return None
        started = self._clock()
        # Exact first: it is one key lookup, while an embedding costs milliseconds of CPU.
        hit = await self._cache.get_exact(call.key)
        lookup_s = self._clock() - started
        if hit is None and self._cfg.cache.semantic:
            call.embedding = await self._embed(call.request.last_user_text)
            if call.embedding is not None:
                started = self._clock()
                hit = await self._cache.get_semantic(call.key, call.embedding)
                lookup_s += self._clock() - started
        call.record.cache = hit.outcome if hit else CacheOutcome.MISS
        self._telemetry.cache_lookup(call.record.cache, lookup_s)
        return hit

    async def _embed(self, text: str) -> Vector | None:
        try:
            vectors = await self._embedder.embed([text])
        except Exception as error:
            # The request can still be served, only without a semantic lookup. Just the type is
            # logged, because an exception message may quote the prompt.
            logger.warning("embedding failed (%s)", type(error).__name__)
            return None
        row: Vector = vectors[0]
        return row

    async def _route(self, call: Call) -> RouteDecision:
        return await self._policy.route(
            RoutingContext(
                # Not the record's id, which may be the client's. Policies hash this one to assign
                # experiment arms, so a client could pick its arm or stay in one for ever.
                request_id=uuid.uuid4().hex,
                tenant=call.record.tenant,
                text=call.request.last_user_text,
                embedding=call.embedding,
            )
        )

    async def _execute(self, call: Call, candidates: list[str]) -> Completion | AnswerStream:
        # Identical requests that arrive together are not merged into one upstream call. Merging
        # would tie them together: when the first caller hangs up, reads slowly or fails, the
        # others need a shared buffer and a new leader. Without it, a burst costs some duplicate
        # calls until the first answer is cached.
        if call.request.stream:
            with self._waiting_for_upstream(call):
                execution = await self._executor.open_stream(candidates, call.request)
            self._served_by(call, execution.model)
            call.record.attempts = execution.attempts
            return AnswerStream(self, call, execution)
        with self._waiting_for_upstream(call):
            result = await self._executor.complete(candidates, call.request)
        self._served_by(call, result.model)
        call.record.attempts = result.attempts
        self._settle(call, result.completion)
        return result.completion

    def _answer_from_cache(self, call: Call, hit: CacheHit) -> Completion | AnswerStream:
        call.record.cache_similarity = hit.similarity
        call.record.model = hit.model
        if call.request.stream:
            return AnswerStream(self, call, _replay(hit.completion))
        self._settle(call, hit.completion)
        return hit.completion

    # --- bookkeeping ------------------------------------------------------------------------

    @contextmanager
    def _waiting_for_upstream(self, call: Call) -> Iterator[None]:
        started = self._clock()
        try:
            yield
        finally:
            call.upstream_s += self._clock() - started

    def _served_by(self, call: Call, model: str) -> None:
        call.record.model = model
        call.record.provider = self._cfg.models[model].provider

    def _settle(self, call: Call, completion: Completion) -> None:
        """The whole answer exists: charge for it, remember it and emit the record."""
        self._charge(call, completion.usage)
        model, fresh = call.record.model, not call.answered_from_cache
        if fresh and model is not None and self._cache is not None and call.key is not None:
            self._spawn(self._cache.put(call.key, call.embedding, completion, model))
        self._finish(call)

    def _settle_partial(self, call: Call, text: str, error: BaseException) -> None:
        """A stream stopped before the upstream reported usage, but the vendor bills what it wrote.

        Charging nothing would let a client dodge the budget by hanging up before the last chunk.
        """
        self._charge(call, estimate_usage(call.request.messages, len(text)))
        self._finish(call, error)

    def _charge(self, call: Call, usage: Usage) -> None:
        record = call.record
        record.usage = usage
        tokens = usage.prompt_tokens, usage.completion_tokens
        record.baseline_cost_nanousd = self._baseline.cost_nanousd(*tokens)
        if record.model is not None and not call.answered_from_cache:
            record.cost_nanousd = self._cfg.models[record.model].cost_nanousd(*tokens)
        if record.cost_nanousd:
            self._spawn(self._budgets.add_nanousd(record.tenant, record.cost_nanousd))

    def _finish(self, call: Call, error: BaseException | None = None) -> None:
        """Every path of a request ends here, and only the first arrival counts."""
        if call.finished:
            return
        call.finished = True
        record = call.record
        record.latency_s = self._clock() - call.started
        record.overhead_s = max(0.0, record.latency_s - call.upstream_s - call.client_s)
        self._emit(record, error)
        self._open_calls -= 1
        if not self._open_calls:
            self._no_open_calls.set()

    def _emit(self, record: RequestRecord, error: BaseException | None) -> None:
        if isinstance(error, GatewayError):
            record.status, record.error_code = error.http_status, error.code
        elif isinstance(error, Exception):
            record.status, record.error_code = GatewayError.http_status, GatewayError.code
        elif error is not None:
            record.status, record.error_code = RequestCancelled.http_status, RequestCancelled.code
        # The executor hangs the attempts it made on the error it raises.
        record.attempts = getattr(error, "attempts", record.attempts)
        self._telemetry.request_finished(record)
        if self._on_record is not None:
            self._on_record(record)

    # --- background work --------------------------------------------------------------------

    def _spawn(self, work: Coroutine[Any, Any, Any]) -> None:
        """Run a write after the response, out of reach of the request's cancellation."""
        task = asyncio.create_task(work)
        self._background.add(task)
        task.add_done_callback(self._reap)

    def _reap(self, task: asyncio.Task[Any]) -> None:
        self._background.discard(task)
        if not task.cancelled() and (error := task.exception()) is not None:
            # Only the type: database errors quote the row, which holds the prompt.
            logger.error("a background write failed (%s)", type(error).__name__)

    async def drain(self, timeout_s: float = 5.0) -> None:
        """Wait for requests to end and for their writes. Call before closing the stores."""
        deadline = asyncio.get_running_loop().time() + timeout_s
        try:
            # A server that runs out of patience cancels its requests but does not wait for them.
            # Closing the stores now would lose their records and charges.
            async with asyncio.timeout_at(deadline):
                await self._no_open_calls.wait()
        except TimeoutError:
            logger.error("shutdown abandoned %d unfinished requests", self._open_calls)
        if not self._background:
            return
        remaining = max(0.0, deadline - asyncio.get_running_loop().time())
        _, late = await asyncio.wait(set(self._background), timeout=remaining)
        if late:
            logger.error("shutdown abandoned %d background writes", len(late))
            for task in late:
                task.cancel()
            await asyncio.wait(late)


class AnswerStream:
    """A streamed answer. ``aclose()`` may come at any time and guarantees the record is emitted.

    Not an async generator, because closing a generator that was never started skips its
    ``finally``: a client that left before the first chunk would go unrecorded.
    """

    def __init__(
        self,
        pipeline: Pipeline,
        call: Call,
        source: StreamExecution | AsyncGenerator[StreamChunk, None],
    ) -> None:
        self._pipeline = pipeline
        self._call = call
        self._source = source
        self._text: list[str] = []
        self._idle_since = pipeline._clock()
        # Opening a stream waits for its first chunk, so that chunk is already here.
        call.record.ttft_s = self._idle_since - call.started

    def __aiter__(self) -> Self:
        return self

    async def __anext__(self) -> StreamChunk:
        self._call.client_s += self._pipeline._clock() - self._idle_since
        try:
            with self._pipeline._waiting_for_upstream(self._call):
                chunk = await anext(self._source)
        except StopAsyncIteration:
            raise
        except BaseException as error:
            self._stopped_early(error)
            raise
        self._idle_since = self._pipeline._clock()
        self._text.append(chunk.delta)
        if chunk.finish_reason is not None:
            # Settled here, not at the end of the iteration, because many clients hang up as soon
            # as they see the finish reason. They did get the whole answer.
            completion = Completion(
                "".join(self._text), chunk.usage or Usage(), chunk.finish_reason
            )
            self._pipeline._settle(self._call, completion)
        return chunk

    async def aclose(self) -> None:
        self._call.client_s += self._pipeline._clock() - self._idle_since
        self._stopped_early(RequestCancelled())
        await self._source.aclose()

    def _stopped_early(self, error: BaseException) -> None:
        if not self._call.finished:
            self._pipeline._settle_partial(self._call, "".join(self._text), error)


async def _replay(completion: Completion) -> AsyncGenerator[StreamChunk, None]:
    yield StreamChunk(delta=completion.text)
    yield StreamChunk(finish_reason=completion.finish_reason, usage=completion.usage)
