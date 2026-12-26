"""The request flow, with a real executor and scripted everything else."""

from __future__ import annotations

import asyncio
import gc
import weakref
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
import pytest

from llmgate.config import GatewayConfig
from llmgate.errors import (
    AllProvidersFailed,
    BudgetExceeded,
    ModelNotFound,
    ProviderError,
    ProviderUnavailable,
    RateLimitExceeded,
    StreamInterrupted,
)
from llmgate.interfaces import (
    CacheHit,
    CacheKey,
    NullTelemetry,
    RateDecision,
    RoutingContext,
    Vector,
)
from llmgate.pipeline import AnswerStream, Call, Pipeline
from llmgate.resilience.executor import Executor
from llmgate.types import (
    CacheOutcome,
    ChatRequest,
    Completion,
    ProviderRequest,
    RequestRecord,
    RouteDecision,
    StreamChunk,
    Tier,
    Usage,
)

USAGE = Usage(prompt_tokens=100, completion_tokens=10)
# 100 * 0.1 + 10 * 0.5 USD per million tokens, and the same tokens at 4 and 20.
WEAK_COST = 100 * 100 + 10 * 500
STRONG_COST = 100 * 4000 + 10 * 20000

CFG = GatewayConfig.model_validate(
    {
        "providers": {"up": {"kind": "mock"}},
        "models": {
            alias: {
                "provider": "up",
                "upstream_model": alias,
                "tier": tier,
                "input_usd_per_mtok": price,
                "output_usd_per_mtok": 5 * price,
            }
            for alias, tier, price in [
                ("small-1", "weak", 0.1),
                ("small-2", "weak", 0.15),
                ("large-1", "strong", 4.0),
                ("large-2", "strong", 5.0),
            ]
        },
        "tenants": {"acme": {"api_key_sha256": "0" * 64, "daily_budget_usd": 1.0}},
        "resilience": {"max_attempts": 1},
    }
)


@dataclass
class Clock:
    now: float = 1000.0

    def __call__(self) -> float:
        return self.now


@dataclass
class World:
    """Every collaborator of the pipeline in one place, logging the order of calls to ``steps``."""

    clock: Clock = field(default_factory=Clock)
    steps: list[str] = field(default_factory=list)
    records: list[RequestRecord] = field(default_factory=list)
    lookups: list[CacheOutcome] = field(default_factory=list)

    # Upstream script: models that fail, and what the others say.
    down: set[str] = field(default_factory=set)
    chunks: tuple[str, ...] = ("hel", "lo")
    breaks_after: int | None = None
    stall_at: int | None = None
    stalls_after_last_chunk: bool = False
    called: list[str] = field(default_factory=list)
    closed: list[str] = field(default_factory=list)
    upstream_s: float = 0.0

    tier: Tier = Tier.WEAK
    routed: list[RoutingContext] = field(default_factory=list)
    router_error: Exception | None = None
    embed_error: Exception | None = None
    embed_s: float = 0.0
    allowed: bool = True
    spent: int = 0
    exact: CacheHit | None = None
    semantic: CacheHit | None = None
    stored: list[tuple[CacheKey, Vector | None, Completion, str]] = field(default_factory=list)
    before_store: Callable[[], Awaitable[object]] | None = None

    # --- Provider
    name: str = "up"

    async def complete(self, request: ProviderRequest) -> Completion:
        chunks = [chunk async for chunk in self.stream(request)]
        return Completion("".join(chunk.delta for chunk in chunks), USAGE)

    async def stream(self, request: ProviderRequest) -> AsyncIterator[StreamChunk]:
        model = request.upstream_model
        self.steps.append("execute")
        self.called.append(model)
        self.clock.now += self.upstream_s
        if model in self.down:
            raise ProviderUnavailable(f"{model} is down")
        try:
            for index, text in enumerate(self.chunks):
                if index == self.breaks_after:
                    raise ProviderUnavailable("connection reset")
                if index == self.stall_at:
                    await asyncio.Event().wait()
                yield StreamChunk(text)
            yield StreamChunk(finish_reason="stop", usage=USAGE)
            if self.stalls_after_last_chunk:
                await asyncio.Event().wait()
        finally:
            self.closed.append(model)

    async def aclose(self) -> None: ...

    # --- Embedder
    dim: int = 2
    version: str = "test"

    async def embed(self, texts: Sequence[str]) -> Vector:
        self.steps.append("embed")
        self.clock.now += self.embed_s
        if self.embed_error:
            raise self.embed_error
        return np.ones((len(texts), 2), dtype=np.float32)

    # --- RoutingPolicy
    async def route(self, ctx: RoutingContext) -> RouteDecision:
        self.steps.append("route")
        self.routed.append(ctx)
        if self.router_error:
            raise self.router_error
        return RouteDecision(self.tier, "test")

    # --- RateLimiter
    async def acquire(
        self, key: str, *, capacity: int, refill_per_s: float, cost: int = 1
    ) -> RateDecision:
        self.steps.append("limit")
        assert (key, capacity, refill_per_s) == ("acme", 20, 1.0)
        return RateDecision(self.allowed, capacity, 7, 0.0 if self.allowed else 2.5)

    # --- BudgetStore
    async def spent_nanousd(self, tenant: str) -> int:
        self.steps.append("budget")
        return self.spent

    async def add_nanousd(self, tenant: str, amount: int) -> int:
        await asyncio.sleep(0)
        self.spent += amount
        return self.spent

    # --- ResponseCache
    def key_for(self, tenant: str, request: ChatRequest) -> CacheKey | None:
        text = request.last_user_text
        return CacheKey(tenant, text, f"{tenant}/{text}") if request.cache else None

    async def get_exact(self, key: CacheKey) -> CacheHit | None:
        self.steps.append("exact")
        return self.exact

    async def get_semantic(self, key: CacheKey, embedding: Vector) -> CacheHit | None:
        self.steps.append("semantic")
        return self.semantic

    async def put(
        self, key: CacheKey, embedding: Vector | None, completion: Completion, model: str
    ) -> None:
        if self.before_store is not None:
            await self.before_store()
        self.steps.append("store")
        self.stored.append((key, embedding, completion, model))

    # An empty cache is falsy, as any container would be. The pipeline must still use it.
    def __len__(self) -> int:
        return len(self.stored)

    # --- wiring
    def pipeline(self, cfg: GatewayConfig = CFG) -> Pipeline:
        world = self

        class Recorder(NullTelemetry):
            def request_finished(self, record: RequestRecord) -> None:
                world.steps.append("record")
                world.records.append(record)

            def cache_lookup(self, outcome: CacheOutcome, seconds: float) -> None:
                world.lookups.append(outcome)

        return Pipeline(
            cfg,
            executor=Executor(cfg, {"up": self}, clock=self.clock),
            embedder=self,
            policy=self,
            limiter=self,
            budgets=self,
            cache=self,
            telemetry=Recorder(),
            clock=self.clock,
        )


@pytest.fixture
def world() -> World:
    return World()


def begin(
    pipeline: Pipeline, model: str = "auto", *, stream: bool = False, cache: bool = True
) -> Call:
    request = ChatRequest.model_validate(
        {
            "model": model,
            "messages": [{"role": "user", "content": "x" * 40}],
            "stream": stream,
            "cache": cache,
        }
    )
    return pipeline.start(request, request_id="r1", tenant="acme", limits=CFG.tenants["acme"])


async def open_stream(pipeline: Pipeline, model: str = "auto") -> AnswerStream:
    answer = await pipeline.handle(begin(pipeline, model, stream=True))
    assert isinstance(answer, AnswerStream)
    return answer


async def let_tasks_run() -> None:
    for _ in range(20):
        await asyncio.sleep(0)


def hit(outcome: CacheOutcome) -> CacheHit:
    return CacheHit(Completion("cached", USAGE), "large-1", outcome, 0.97, "matched")


# --- order and caching ----------------------------------------------------------------------


async def test_a_miss_runs_every_step_in_order_and_embeds_once(world: World) -> None:
    pipeline = world.pipeline()
    answer = await pipeline.handle(begin(pipeline))
    await pipeline.drain()

    assert answer == Completion("hello", USAGE)
    assert world.steps == [
        *("limit", "budget", "exact", "embed", "semantic", "route", "execute", "record", "store")
    ]
    [(_, embedding, completion, model)] = world.stored
    assert embedding is world.routed[0].embedding is not None
    assert (completion, model) == (answer, "small-1")


async def test_an_exact_hit_costs_no_embedding_and_no_upstream_call(world: World) -> None:
    world.exact = hit(CacheOutcome.EXACT)
    pipeline = world.pipeline()
    answer = await pipeline.handle(begin(pipeline))
    await pipeline.drain()

    assert isinstance(answer, Completion) and answer.text == "cached"
    assert world.steps == ["limit", "budget", "exact", "record"]
    [record] = world.records
    assert (record.cache, record.model, record.cost_nanousd) == (CacheOutcome.EXACT, "large-1", 0)
    assert record.baseline_cost_nanousd == STRONG_COST
    assert world.spent == 0


async def test_a_semantic_hit_stops_before_the_router(world: World) -> None:
    world.semantic = hit(CacheOutcome.SEMANTIC)
    pipeline = world.pipeline()
    await pipeline.handle(begin(pipeline))

    assert world.steps == ["limit", "budget", "exact", "embed", "semantic", "record"]
    assert world.records[0].cache_similarity == 0.97
    assert world.lookups == [CacheOutcome.SEMANTIC]


async def test_a_request_that_opts_out_of_caching_is_a_bypass_not_a_miss(world: World) -> None:
    pipeline = world.pipeline()
    await pipeline.handle(begin(pipeline, cache=False))
    await pipeline.drain()

    assert world.steps == ["limit", "budget", "route", "execute", "record"]
    assert world.records[0].cache is CacheOutcome.BYPASS
    assert world.lookups == []


async def test_without_semantic_caching_a_pinned_model_needs_no_embedding(world: World) -> None:
    cfg = CFG.model_copy(update={"cache": CFG.cache.model_copy(update={"semantic": False})})
    pipeline = world.pipeline(cfg)
    await pipeline.handle(begin(pipeline, "small-1"))
    assert "embed" not in world.steps


async def test_a_broken_embedder_only_disables_the_semantic_lookup(world: World) -> None:
    world.embed_error = RuntimeError("no session")
    pipeline = world.pipeline()
    assert isinstance(await pipeline.handle(begin(pipeline)), Completion)
    assert "semantic" not in world.steps
    assert world.routed[0].embedding is None


# --- choosing models ------------------------------------------------------------------------


async def test_the_router_picks_the_tier_and_the_first_model_answers(world: World) -> None:
    world.tier = Tier.STRONG
    pipeline = world.pipeline()
    await pipeline.handle(begin(pipeline))
    assert world.called == ["large-1"]
    assert world.records[0].cost_nanousd == STRONG_COST


async def test_a_named_tier_skips_the_router_and_fails_over_inside_it(world: World) -> None:
    world.down = {"small-1"}
    pipeline = world.pipeline()
    await pipeline.handle(begin(pipeline, "weak"))
    assert world.routed == []
    assert world.called == ["small-1", "small-2"]


async def test_a_named_model_is_never_replaced_by_another(world: World) -> None:
    world.down = {"small-1"}
    pipeline = world.pipeline()
    with pytest.raises(AllProvidersFailed):
        await pipeline.handle(begin(pipeline, "small-1"))
    assert world.called == ["small-1"]
    assert world.routed == []


async def test_weak_escalates_to_strong_when_every_weak_model_is_down(world: World) -> None:
    world.down = {"small-1", "small-2"}
    pipeline = world.pipeline()
    await pipeline.handle(begin(pipeline))

    [record] = world.records
    assert world.called == ["small-1", "small-2", "large-1"]
    assert (record.model, record.cost_nanousd) == ("large-1", STRONG_COST)
    assert record.route is not None and record.route.tier is Tier.WEAK


async def test_strong_never_falls_back_to_weak(world: World) -> None:
    world.tier, world.down = Tier.STRONG, {"large-1", "large-2"}
    pipeline = world.pipeline()
    with pytest.raises(AllProvidersFailed):
        await pipeline.handle(begin(pipeline))

    [record] = world.records
    assert world.called == ["large-1", "large-2"]
    assert (record.status, record.error_code) == (503, "all_providers_failed")
    assert [a.outcome for a in record.attempts] == ["provider_unavailable"] * 2


async def test_an_unknown_model_is_refused_before_any_work(world: World) -> None:
    pipeline = world.pipeline()
    with pytest.raises(ModelNotFound):
        await pipeline.handle(begin(pipeline, "gpt-nope"))
    assert world.steps == ["limit", "budget", "record"]
    assert world.records[0].status == 404


# --- limits and money -----------------------------------------------------------------------


async def test_a_rate_limited_request_reads_neither_budget_nor_cache(world: World) -> None:
    world.allowed = False
    pipeline = world.pipeline()
    call = begin(pipeline)
    with pytest.raises(RateLimitExceeded) as caught:
        await pipeline.handle(call)
    assert caught.value.retry_after == 2.5
    assert call.rate is not None and call.rate.remaining == 7
    assert world.steps == ["limit", "record"]
    assert (world.records[0].status, world.records[0].cache) == (429, CacheOutcome.BYPASS)


async def test_a_spent_budget_stops_the_request_before_the_cache(world: World) -> None:
    world.spent = 1_000_000_000
    pipeline = world.pipeline()
    with pytest.raises(BudgetExceeded):
        await pipeline.handle(begin(pipeline))
    assert world.steps == ["limit", "budget", "record"]


async def test_cost_and_baseline_use_the_answering_and_the_first_strong_model(
    world: World,
) -> None:
    pipeline = world.pipeline()
    await pipeline.handle(begin(pipeline))
    await pipeline.drain()
    [record] = world.records
    assert record.usage == USAGE
    assert record.cost_nanousd == world.spent == WEAK_COST
    assert record.baseline_cost_nanousd == STRONG_COST


# --- time -----------------------------------------------------------------------------------


async def test_overhead_excludes_waiting_for_the_upstream_and_for_the_client(
    world: World,
) -> None:
    world.upstream_s, world.embed_s = 5.0, 0.25
    pipeline = world.pipeline()
    answer = await open_stream(pipeline)
    async for _ in answer:
        world.clock.now += 3.0  # a slow reader

    [record] = world.records
    assert record.ttft_s == pytest.approx(5.25)
    assert record.latency_s == pytest.approx(5.25 + 2 * 3.0)
    assert record.overhead_s == pytest.approx(0.25)


async def test_time_a_client_spent_not_reading_before_it_left_is_not_overhead(
    world: World,
) -> None:
    answer = await open_stream(world.pipeline())
    await anext(answer)
    world.clock.now += 30.0
    await answer.aclose()
    assert world.records[0].overhead_s == 0.0


# --- streams --------------------------------------------------------------------------------


async def test_a_finished_stream_is_charged_cached_and_recorded_once(world: World) -> None:
    pipeline = world.pipeline()
    answer = await open_stream(pipeline)
    assert [chunk.delta async for chunk in answer] == ["hel", "lo", ""]
    await answer.aclose()
    await pipeline.drain()

    [record] = world.records
    assert (record.status, record.stream, record.cost_nanousd) == (200, True, WEAK_COST)
    assert [a.outcome for a in record.attempts] == ["ok"]
    assert world.stored[0][2] == Completion("hello", USAGE)
    assert world.spent == WEAK_COST


async def test_a_client_that_hangs_up_on_the_finish_reason_got_the_whole_answer(
    world: World,
) -> None:
    pipeline = world.pipeline()
    answer = await open_stream(pipeline)
    for _ in range(3):
        await anext(answer)
    await answer.aclose()
    await pipeline.drain()
    assert [r.status for r in world.records] == [200]
    assert len(world.stored) == 1
    assert world.spent == WEAK_COST


@pytest.mark.parametrize("chunks_read", [0, 1])
async def test_leaving_early_closes_the_upstream_and_charges_an_estimate(
    world: World, chunks_read: int
) -> None:
    world.chunks = ("a" * 40, "b" * 40)
    pipeline = world.pipeline()
    answer = await open_stream(pipeline)
    for _ in range(chunks_read):
        await anext(answer)
    await answer.aclose()
    await answer.aclose()
    await pipeline.drain()

    assert world.closed == ["small-1"]
    [record] = world.records
    assert (record.status, record.error_code) == (499, "cancelled")
    # The prompt has 40 characters, and four count as one token.
    assert record.usage == Usage(10, 10 * chunks_read)
    assert record.cost_nanousd == world.spent == 10 * 100 + 10 * chunks_read * 500
    assert world.stored == []


async def test_an_upstream_that_breaks_mid_stream_is_recorded_and_not_cached(
    world: World,
) -> None:
    world.breaks_after = 1
    pipeline = world.pipeline()
    answer = await open_stream(pipeline)
    with pytest.raises(StreamInterrupted):
        _ = [chunk async for chunk in answer]
    await answer.aclose()
    await pipeline.drain()

    [record] = world.records
    assert (record.status, record.error_code) == (502, "stream_interrupted")
    assert [a.outcome for a in record.attempts] == ["stream_interrupted"]
    assert record.cost_nanousd == world.spent > 0
    assert world.stored == []


async def cancel_a_reader_of(answer: AnswerStream) -> None:
    async def read() -> None:
        async for _ in answer:
            pass

    reader = asyncio.create_task(read())
    await let_tasks_run()
    reader.cancel()
    with pytest.raises(asyncio.CancelledError):
        await reader
    await answer.aclose()


async def test_cancelling_a_reader_mid_stream_records_once(world: World) -> None:
    world.stall_at = 1
    await cancel_a_reader_of(await open_stream(world.pipeline()))
    assert world.closed == ["small-1"]
    assert [r.status for r in world.records] == [499]


async def test_cancellation_after_the_last_chunk_does_not_charge_twice(world: World) -> None:
    world.stalls_after_last_chunk = True
    pipeline = world.pipeline()
    await cancel_a_reader_of(await open_stream(pipeline))
    await pipeline.drain()
    assert [r.status for r in world.records] == [200]
    assert world.records[0].usage == USAGE
    assert world.spent == WEAK_COST


async def test_a_cached_answer_is_replayed_as_a_stream(world: World) -> None:
    world.exact = hit(CacheOutcome.EXACT)
    pipeline = world.pipeline()
    chunks = [chunk async for chunk in await open_stream(pipeline)]
    await pipeline.drain()

    assert "".join(chunk.delta for chunk in chunks) == "cached"
    assert (chunks[-1].finish_reason, chunks[-1].usage) == ("stop", USAGE)
    [record] = world.records
    assert (record.status, record.cost_nanousd) == (200, 0)
    assert world.stored == [] and world.spent == 0


# --- other endings --------------------------------------------------------------------------


async def test_cancelling_a_waiting_request_closes_the_upstream_and_records_once(
    world: World,
) -> None:
    world.stall_at = 1
    pipeline = world.pipeline()
    task = asyncio.create_task(pipeline.handle(begin(pipeline)))
    await let_tasks_run()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert world.closed == ["small-1"]
    assert [(r.status, r.error_code) for r in world.records] == [(499, "cancelled")]


async def test_a_bug_in_a_component_is_recorded_as_an_internal_error(world: World) -> None:
    world.router_error = KeyError("oops")
    pipeline = world.pipeline()
    with pytest.raises(KeyError):
        await pipeline.handle(begin(pipeline))
    assert [(r.status, r.error_code) for r in world.records] == [(500, "internal_error")]


async def test_a_broken_record_sink_does_not_cause_a_second_record(world: World) -> None:
    def explode(record: RequestRecord) -> None:
        raise OSError

    pipeline = world.pipeline()
    pipeline._on_record = explode
    with pytest.raises(OSError):
        await pipeline.handle(begin(pipeline))
    assert len(world.records) == 1


async def test_a_rejected_request_is_recorded_without_a_call(world: World) -> None:
    world.pipeline().reject(ProviderError("x"), request_id="r9", tenant="")
    [record] = world.records
    assert (record.request_id, record.status, record.cache) == ("r9", 502, CacheOutcome.BYPASS)


# --- background writes ----------------------------------------------------------------------


async def test_a_slow_cache_write_does_not_hold_up_the_answer(world: World) -> None:
    release = asyncio.Event()
    world.before_store = release.wait
    pipeline = world.pipeline()
    assert isinstance(await pipeline.handle(begin(pipeline)), Completion)
    assert world.stored == [] and len(world.records) == 1

    draining = asyncio.create_task(pipeline.drain())
    await asyncio.sleep(0)
    assert not draining.done()
    release.set()
    await draining
    assert len(world.stored) == 1


async def test_a_background_write_survives_garbage_collection(world: World) -> None:
    waiting: list[weakref.ref[asyncio.Future[None]]] = []

    async def wait_on_a_future_nobody_else_holds() -> None:
        future: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        waiting.append(weakref.ref(future))
        await future

    world.before_store = wait_on_a_future_nobody_else_holds
    pipeline = world.pipeline()
    await pipeline.handle(begin(pipeline))
    await let_tasks_run()
    gc.collect()

    future = waiting[0]()
    assert future is not None
    future.set_result(None)
    await pipeline.drain()
    assert len(world.stored) == 1


async def test_a_failed_cache_write_does_not_lose_the_charge(
    world: World, caplog: pytest.LogCaptureFixture
) -> None:
    async def fail() -> None:
        raise ValueError("row contains: the whole prompt")

    world.before_store = fail
    pipeline = world.pipeline()
    await pipeline.handle(begin(pipeline))
    await pipeline.drain()
    assert world.spent == WEAK_COST
    assert "background write failed (ValueError)" in caplog.text
    assert "prompt" not in caplog.text


async def test_shutdown_gives_up_on_a_stuck_write_and_says_so(
    world: World, caplog: pytest.LogCaptureFixture
) -> None:
    world.before_store = asyncio.Event().wait
    pipeline = world.pipeline()
    await pipeline.handle(begin(pipeline))
    await pipeline.drain(timeout_s=0.01)
    assert "abandoned 1 background writes" in caplog.text
