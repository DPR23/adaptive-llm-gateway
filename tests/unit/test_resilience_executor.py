"""Executor tests run on virtual time: a 60 s deadline is exercised exactly, and instantly."""

from __future__ import annotations

import asyncio
import contextlib
import functools
import random
import selectors
from collections import Counter
from collections.abc import AsyncIterator, Callable, Coroutine, Sequence
from dataclasses import dataclass, field

import pytest

from llmgate.config import GatewayConfig
from llmgate.errors import (
    AllProvidersFailed,
    ProviderAuthFailed,
    ProviderError,
    ProviderRateLimited,
    ProviderRejected,
    ProviderTimeout,
    ProviderUnavailable,
    StreamInterrupted,
)
from llmgate.interfaces import NullTelemetry
from llmgate.resilience import Executor
from llmgate.types import (
    AttemptRecord,
    ChatRequest,
    Completion,
    ProviderRequest,
    StreamChunk,
    Usage,
)

HANG = 1e6
END = StreamChunk(finish_reason="stop", usage=Usage(3, 2))
REQUEST = ChatRequest.model_validate({"messages": [{"role": "user", "content": "hi"}]})


# --- virtual time ---------------------------------------------------------------------------


class _JumpingSelector(selectors.DefaultSelector):
    """Instead of blocking until the next timer, moves the clock there."""

    now = 0.0

    def select(self, timeout: float | None = None) -> list:
        events = super().select(0)
        if not events:
            if timeout is None:
                raise RuntimeError("deadlock: every task is waiting and no timer is set")
            self.now += timeout
        return events


class _VirtualLoop(asyncio.SelectorEventLoop):
    def __init__(self) -> None:
        self._jumping = _JumpingSelector()
        super().__init__(self._jumping)

    def time(self) -> float:
        return self._jumping.now


def virtual_time(test: Callable[..., Coroutine[None, None, None]]) -> Callable[..., None]:
    @functools.wraps(test)
    def run(*args: object, **kwargs: object) -> None:
        with asyncio.Runner(loop_factory=_VirtualLoop) as runner:
            runner.run(test(*args, **kwargs))

    return run


def now() -> float:
    return asyncio.get_running_loop().time()


# --- fakes ----------------------------------------------------------------------------------


@dataclass
class Call:
    """What the fake does with one call: wait, then fail or answer with the given chunks."""

    error: Exception | None = None
    after: float = 0.0
    chunks: Sequence[StreamChunk] = (StreamChunk("a"), StreamChunk("b"), END)
    gap: float = 0.0
    # Raised after all the chunks were sent.
    breaks_with: Exception | None = None


@dataclass
class FakeProvider:
    """Plays a script per upstream model; the last entry repeats."""

    script: dict[str, list[Call]]
    name: str = "fake"
    requests: list[ProviderRequest] = field(default_factory=list)
    open_streams: int = 0

    @property
    def called(self) -> list[str]:
        return [request.upstream_model.removeprefix("up-") for request in self.requests]

    def _next(self, request: ProviderRequest) -> Call:
        self.requests.append(request)
        calls = self.script.get(request.upstream_model.removeprefix("up-"), [Call()])
        return calls.pop(0) if len(calls) > 1 else calls[0]

    async def complete(self, request: ProviderRequest) -> Completion:
        call = self._next(request)
        await asyncio.sleep(call.after)
        if call.error:
            raise call.error
        return Completion("answer", Usage(3, 2))

    async def stream(self, request: ProviderRequest) -> AsyncIterator[StreamChunk]:
        call = self._next(request)
        self.open_streams += 1
        try:
            await asyncio.sleep(call.after)
            if call.error:
                raise call.error
            for chunk in call.chunks:
                yield chunk
                await asyncio.sleep(call.gap)
            if call.breaks_with:
                raise call.breaks_with
        finally:
            self.open_streams -= 1

    async def aclose(self) -> None: ...


class Recorder(NullTelemetry):
    def __init__(self) -> None:
        self.attempts: list[tuple[str, str, float]] = []
        self.changes: list[tuple[str, str]] = []

    def attempt_finished(self, record: AttemptRecord) -> None:
        # Copied at once: a record that changes after it was emitted must not pass.
        self.attempts.append((record.model, record.outcome, record.latency_s))

    def breaker_changed(self, model: str, state: str) -> None:
        self.changes.append((model, state))


@dataclass
class Gateway:
    executor: Executor
    provider: FakeProvider
    telemetry: Recorder
    pauses: list[float]

    async def trip(self, *models: str) -> None:
        """Opens the breakers of these models by failing calls to each on its own."""
        saved = self.provider.script
        self.provider.script = {m: [Call(ProviderAuthFailed())] for m in models}
        for model in models:
            while self.executor.breaker_states()[model] != "open":
                with contextlib.suppress(AllProvidersFailed):
                    await self.executor.complete([model], REQUEST)
        self.provider.script = saved
        self.provider.requests.clear()
        self.telemetry.attempts.clear()
        self.telemetry.changes.clear()
        self.pauses.clear()

    async def trip_and_cool_down(self, *models: str) -> None:
        await self.trip(*models)
        await asyncio.sleep(10)
        assert all(self.executor.breaker_states()[m] == "half_open" for m in models)


def make(script: dict[str, list[Call]] | None = None, **resilience: float) -> Gateway:
    settings = {
        "max_attempts": 2,
        "backoff_base_s": 0.1,
        "backoff_cap_s": 2.0,
        "deadline_s": 60.0,
        "breaker_window": 10,
        "breaker_min_calls": 3,
        "breaker_failure_ratio": 0.5,
        "breaker_open_s": 10.0,
        **resilience,
    }
    price = {"input_usd_per_mtok": 1, "output_usd_per_mtok": 1}
    cfg = GatewayConfig.model_validate(
        {
            "providers": {"p": {"kind": "mock"}, "q": {"kind": "mock"}},
            "models": {
                "a": {"provider": "p", "upstream_model": "up-a", "tier": "weak", **price},
                "b": {"provider": "q", "upstream_model": "up-b", "tier": "weak", **price},
                "c": {"provider": "q", "upstream_model": "up-c", "tier": "strong", **price},
            },
            "tenants": {},
            "resilience": settings,
        }
    )
    provider = FakeProvider(script or {})
    telemetry = Recorder()
    pauses: list[float] = []

    async def sleep(seconds: float) -> None:
        pauses.append(seconds)
        await asyncio.sleep(seconds)

    executor = Executor(
        cfg,
        {"p": provider, "q": provider},
        telemetry,
        clock=now,
        sleep=sleep,
        rng=random.Random(0),
    )
    return Gateway(executor, provider, telemetry, pauses)


def summary(attempts: Sequence[AttemptRecord]) -> list[tuple[str, int, str]]:
    return [(a.model, a.attempt, a.outcome) for a in attempts]


async def drain(stream: AsyncIterator[StreamChunk]) -> str:
    return "".join([chunk.delta async for chunk in stream])


# --- building the upstream request ----------------------------------------------------------


@virtual_time
async def test_provider_request_is_built_from_the_model_config() -> None:
    gw = make()
    await gw.executor.complete(["a"], REQUEST)
    explicit = REQUEST.model_copy(update={"max_tokens": 7, "temperature": 0.5})
    await gw.executor.complete(["c"], explicit)
    first, second = gw.provider.requests
    assert first == ProviderRequest("up-a", tuple(REQUEST.messages), 1024, None)
    assert second == ProviderRequest("up-c", tuple(REQUEST.messages), 7, 0.5)


# --- retry and failover ---------------------------------------------------------------------


@virtual_time
async def test_first_try_success() -> None:
    gw = make({"a": [Call(after=0.3)]})
    result = await gw.executor.complete(["a", "b"], REQUEST)
    assert (result.completion.text, result.model, result.provider) == ("answer", "a", "p")
    assert result.attempts == [AttemptRecord("a", "p", "ok", pytest.approx(0.3), 1)]
    assert gw.telemetry.attempts == [("a", "ok", pytest.approx(0.3))]


@virtual_time
async def test_retries_the_same_model_before_failing_over() -> None:
    gw = make({"a": [Call(ProviderUnavailable()), Call()]})
    result = await gw.executor.complete(["a", "b"], REQUEST)
    assert summary(result.attempts) == [("a", 1, "provider_unavailable"), ("a", 2, "ok")]
    assert len(gw.pauses) == 1


@virtual_time
async def test_backoff_grows_with_each_failure_of_the_same_model() -> None:
    gw = make({"a": [Call(ProviderUnavailable())]}, max_attempts=4, breaker_min_calls=10)
    await gw.executor.complete(["a", "b"], REQUEST)
    rng = random.Random(0)
    assert gw.pauses == [rng.uniform(0, ceiling) for ceiling in (0.1, 0.2, 0.4)]


@virtual_time
async def test_attempts_are_recorded_in_order_across_failover() -> None:
    gw = make({"a": [Call(ProviderUnavailable()), Call(ProviderTimeout())]})
    result = await gw.executor.complete(["a", "b"], REQUEST)
    expected = [("a", 1, "provider_unavailable"), ("a", 2, "provider_timeout"), ("b", 1, "ok")]
    assert summary(result.attempts) == expected
    assert (result.model, result.provider) == ("b", "q")
    assert [a[:2] for a in gw.telemetry.attempts] == [(m, o) for m, _, o in expected]


@virtual_time
async def test_all_candidates_fail() -> None:
    gw = make(
        {"a": [Call(ProviderUnavailable())], "b": [Call(ProviderRateLimited(retry_after=1.5))]}
    )
    with pytest.raises(AllProvidersFailed) as caught:
        await gw.executor.complete(["a", "b"], REQUEST)
    assert summary(caught.value.attempts) == [
        ("a", 1, "provider_unavailable"),
        ("a", 2, "provider_unavailable"),
        ("b", 1, "provider_rate_limited"),
        ("b", 2, "provider_rate_limited"),
    ]
    assert len(gw.pauses) == 2  # none after a model's last attempt
    assert caught.value.message == "a: provider_unavailable; b: provider_rate_limited"
    assert caught.value.retry_after == 1.5
    assert isinstance(caught.value.__cause__, ProviderRateLimited)


@virtual_time
async def test_no_candidates() -> None:
    with pytest.raises(AllProvidersFailed) as caught:
        await make().executor.complete([], REQUEST)
    assert caught.value.attempts == []


@pytest.mark.parametrize("error", [ProviderAuthFailed(), ProviderError()])
@virtual_time
async def test_a_non_retryable_error_fails_over_without_a_retry(error: ProviderError) -> None:
    gw = make({"a": [Call(error)]})
    result = await gw.executor.complete(["a", "b"], REQUEST)
    assert summary(result.attempts) == [("a", 1, error.code), ("b", 1, "ok")]
    assert now() == 0


@virtual_time
async def test_a_rejected_request_is_neither_retried_nor_failed_over() -> None:
    gw = make({"a": [Call(ProviderUnavailable()), Call(ProviderRejected("bad role"))]})
    with pytest.raises(ProviderRejected, match="bad role") as caught:
        await gw.executor.complete(["a", "b"], REQUEST)
    assert summary(caught.value.attempts) == [
        ("a", 1, "provider_unavailable"),
        ("a", 2, "provider_rejected"),
    ]


@virtual_time
async def test_an_adapter_bug_propagates_unchanged() -> None:
    gw = make({"a": [Call(KeyError("choices"))]})
    with pytest.raises(KeyError):
        await gw.executor.complete(["a", "b"], REQUEST)


# --- waiting versus moving on ---------------------------------------------------------------


@virtual_time
async def test_moves_on_when_the_provider_asks_for_a_long_wait() -> None:
    gw = make({"a": [Call(ProviderRateLimited(retry_after=5)), Call()]})
    result = await gw.executor.complete(["a", "b"], REQUEST)
    assert summary(result.attempts) == [("a", 1, "provider_rate_limited"), ("b", 1, "ok")]
    assert now() == 0


@virtual_time
async def test_short_retry_after_is_waited_out_on_the_same_model() -> None:
    gw = make({"a": [Call(ProviderRateLimited(retry_after=1)), Call()]})
    result = await gw.executor.complete(["a", "b"], REQUEST)
    assert result.model == "a"
    assert 1.0 <= now() <= 1.1


@pytest.mark.parametrize("fallback_open", [False, True])
@virtual_time
async def test_a_long_wait_is_accepted_when_there_is_nowhere_to_go(fallback_open: bool) -> None:
    gw = make({"a": [Call(ProviderRateLimited(retry_after=5)), Call()]})
    if fallback_open:
        await gw.trip("b")
    begun = now()
    result = await gw.executor.complete(["a", "b"] if fallback_open else ["a"], REQUEST)
    assert result.model == "a"
    assert 5.0 <= now() - begun <= 5.1


@virtual_time
async def test_a_slow_failure_is_not_repeated_while_a_fallback_is_free() -> None:
    gw = make({"a": [Call(ProviderTimeout(), after=30)]})
    result = await gw.executor.complete(["a", "b"], REQUEST)
    assert summary(result.attempts) == [("a", 1, "provider_timeout"), ("b", 1, "ok")]
    assert now() == 30


# --- deadline -------------------------------------------------------------------------------


@virtual_time
async def test_deadline_cuts_off_a_call_in_flight() -> None:
    gw = make({"a": [Call(after=HANG)]}, deadline_s=5)
    with pytest.raises(AllProvidersFailed) as caught:
        await gw.executor.complete(["a", "b"], REQUEST)
    assert now() == pytest.approx(5)
    assert summary(caught.value.attempts) == [("a", 1, "provider_timeout")]
    assert caught.value.attempts[0].latency_s == pytest.approx(5)
    assert gw.telemetry.attempts == [("a", "provider_timeout", pytest.approx(5))]


@virtual_time
async def test_deadline_is_shared_by_all_attempts() -> None:
    gw = make({"a": [Call(ProviderUnavailable(), after=3)], "b": [Call(after=HANG)]}, deadline_s=5)
    with pytest.raises(AllProvidersFailed) as caught:
        await gw.executor.complete(["a", "b", "c"], REQUEST)
    assert now() == pytest.approx(5)
    assert [(a.model, a.latency_s) for a in caught.value.attempts] == [
        ("a", pytest.approx(3)),
        ("b", pytest.approx(2)),
    ]


@virtual_time
async def test_never_sleeps_past_the_deadline() -> None:
    gw = make({"a": [Call(ProviderRateLimited(retry_after=6))]}, deadline_s=5)
    with pytest.raises(AllProvidersFailed) as caught:
        await gw.executor.complete(["a"], REQUEST)
    # Fails at once: holding the client for 5 s would change nothing.
    assert now() == 0
    assert caught.value.retry_after == 6


@virtual_time
async def test_a_backoff_that_overruns_the_deadline_starts_no_call() -> None:
    gw = make({"a": [Call(ProviderUnavailable())]}, deadline_s=5)

    async def oversleep(_: float) -> None:
        await asyncio.sleep(5)

    gw.executor._sleep = oversleep
    with pytest.raises(AllProvidersFailed) as caught:
        await gw.executor.complete(["a", "b"], REQUEST)
    assert summary(caught.value.attempts) == [("a", 1, "provider_unavailable")]


@virtual_time
async def test_hanging_with_the_whole_budget_counts_against_the_breaker() -> None:
    gw = make({"a": [Call(after=HANG)]}, deadline_s=5)
    for _ in range(3):
        with pytest.raises(AllProvidersFailed):
            await gw.executor.complete(["a"], REQUEST)
    assert gw.executor.breaker_states()["a"] == "open"


@virtual_time
async def test_a_hanging_model_does_not_open_the_breaker_of_its_fallback() -> None:
    slow_failure = Call(ProviderTimeout(), after=4)
    gw = make({"a": [slow_failure], "b": [Call(after=2)]}, deadline_s=5, breaker_min_calls=10)
    for _ in range(9):
        with pytest.raises(AllProvidersFailed):
            await gw.executor.complete(["a", "b"], REQUEST)
    # b needs 2 s and only ever got 1 s. With a out of the way it is as good as ever.
    for _ in range(3):
        assert (await gw.executor.complete(["b"], REQUEST)).model == "b"
    assert gw.executor.breaker_states()["b"] == "closed"
    assert ("b", "open") not in gw.telemetry.changes


# --- breaker --------------------------------------------------------------------------------


@virtual_time
async def test_skips_a_candidate_with_an_open_breaker() -> None:
    gw = make()
    await gw.trip("a")
    result = await gw.executor.complete(["a", "b"], REQUEST)
    assert summary(result.attempts) == [("b", 1, "ok")]
    assert gw.provider.called == ["b"]


@virtual_time
async def test_all_candidates_open_fails_fast_and_says_when_to_come_back() -> None:
    gw = make()
    await gw.trip("a")
    await asyncio.sleep(4)
    await gw.trip("b")
    with pytest.raises(AllProvidersFailed) as caught:
        await gw.executor.complete(["a", "b"], REQUEST)
    assert gw.provider.called == []
    assert caught.value.attempts == []
    assert caught.value.message == "a: circuit_open; b: circuit_open"
    assert caught.value.retry_after == pytest.approx(6)


@virtual_time
async def test_a_breaker_that_opens_mid_request_ends_the_retries() -> None:
    gw = make({"a": [Call(ProviderUnavailable())]}, max_attempts=10)
    result = await gw.executor.complete(["a", "b"], REQUEST)
    assert gw.provider.called == ["a", "a", "a", "b"]
    assert len(gw.pauses) == 2  # waiting for a model that will be refused is pointless
    assert result.model == "b"
    assert gw.telemetry.changes == [("a", "open")]


@virtual_time
async def test_rejected_requests_never_open_the_breaker() -> None:
    gw = make({"a": [Call(ProviderRejected())]})
    for _ in range(20):
        with pytest.raises(ProviderRejected):
            await gw.executor.complete(["a"], REQUEST)
    assert gw.executor.breaker_states() == {"a": "closed", "b": "closed", "c": "closed"}


@virtual_time
async def test_only_one_of_many_concurrent_requests_probes() -> None:
    gw = make({"a": [Call(after=1)]})
    await gw.trip_and_cool_down("a")
    results = await asyncio.gather(*(gw.executor.complete(["a", "b"], REQUEST) for _ in range(50)))
    assert Counter(r.model for r in results) == {"a": 1, "b": 49}
    assert gw.executor.breaker_states()["a"] == "closed"
    assert gw.telemetry.changes == [("a", "half_open"), ("a", "closed")]


@virtual_time
async def test_a_failed_probe_moves_on_without_a_retry() -> None:
    gw = make({"a": [Call(ProviderUnavailable())]})
    await gw.trip_and_cool_down("a")
    result = await gw.executor.complete(["a", "b"], REQUEST)
    assert summary(result.attempts) == [("a", 1, "provider_unavailable"), ("b", 1, "ok")]
    assert gw.executor.breaker_states()["a"] == "open"


# --- cancellation ---------------------------------------------------------------------------


async def cancel_after(delay: float, work: Coroutine[None, None, object]) -> None:
    task = asyncio.ensure_future(work)
    await asyncio.sleep(delay)
    assert not task.done()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.parametrize("method", ["complete", "open_stream"])
@virtual_time
async def test_a_cancelled_probe_gives_its_slot_back(method: str) -> None:
    gw = make({"a": [Call(after=5), Call()]})
    await gw.trip_and_cool_down("a")
    await cancel_after(1, getattr(gw.executor, method)(["a"], REQUEST))
    assert gw.executor.breaker_states()["a"] == "half_open"
    assert gw.provider.open_streams == 0
    assert (await gw.executor.complete(["a"], REQUEST)).model == "a"
    assert gw.executor.breaker_states()["a"] == "closed"


@virtual_time
async def test_a_probe_that_hits_an_adapter_bug_gives_its_slot_back() -> None:
    gw = make({"a": [Call(KeyError()), Call()]})
    await gw.trip_and_cool_down("a")
    with pytest.raises(KeyError):
        await gw.executor.complete(["a"], REQUEST)
    assert (await gw.executor.complete(["a"], REQUEST)).model == "a"


@pytest.mark.parametrize("method", ["complete", "open_stream"])
@virtual_time
async def test_cancelled_calls_are_not_upstream_failures(method: str) -> None:
    gw = make({"a": [Call(after=5)]})
    for _ in range(10):
        await cancel_after(1, getattr(gw.executor, method)(["a", "b"], REQUEST))
    assert gw.executor.breaker_states()["a"] == "closed"
    assert gw.provider.called == ["a"] * 10
    assert gw.telemetry.attempts == []


@virtual_time
async def test_cancelled_while_backing_off() -> None:
    gw = make({"a": [Call(ProviderRateLimited(retry_after=5))]})
    await cancel_after(1, gw.executor.complete(["a"], REQUEST))
    await asyncio.sleep(20)
    assert gw.provider.called == ["a"]


@virtual_time
async def test_cancellation_at_the_deadline_is_still_a_cancellation() -> None:
    gw = make({"a": [Call(after=HANG)]}, deadline_s=5)
    task = asyncio.ensure_future(gw.executor.complete(["a"], REQUEST))
    asyncio.get_running_loop().call_at(5, task.cancel)
    with pytest.raises(asyncio.CancelledError):
        await task


# --- streams --------------------------------------------------------------------------------


@virtual_time
async def test_stream_delivers_every_chunk_in_order() -> None:
    gw = make({"a": [Call(after=0.5, gap=0.1)]})
    stream = await gw.executor.open_stream(["a", "b"], REQUEST)
    assert (stream.model, stream.provider) == ("a", "p")
    assert stream.ttft_s == pytest.approx(0.5)
    assert gw.telemetry.attempts == []
    chunks = [chunk async for chunk in stream]
    assert chunks == [StreamChunk("a"), StreamChunk("b"), END]
    # 0.5 s to the first chunk, then three gaps.
    assert stream.attempts == [AttemptRecord("a", "p", "ok", pytest.approx(0.8), 1)]
    assert gw.telemetry.attempts == [("a", "ok", pytest.approx(0.8))]
    assert [chunk async for chunk in stream] == []


@virtual_time
async def test_nothing_beyond_the_first_chunk_is_read_ahead() -> None:
    produced = []

    class Counting(FakeProvider):
        async def stream(self, request: ProviderRequest) -> AsyncIterator[StreamChunk]:
            for text in "xyz":
                produced.append(text)
                yield StreamChunk(text)

    gw = make()
    gw.executor._providers = {"p": Counting({})}
    stream = await gw.executor.open_stream(["a"], REQUEST)
    await asyncio.sleep(1)
    assert produced == ["x"]
    assert (await anext(stream)).delta == "x"
    assert produced == ["x"]
    assert (await anext(stream)).delta == "y"
    assert produced == ["x", "y"]
    await stream.aclose()


@virtual_time
async def test_failures_before_the_first_chunk_are_invisible_and_ttft_includes_them() -> None:
    gw = make(
        {
            "a": [Call(ProviderAuthFailed(), after=1)],
            "b": [Call(ProviderTimeout(), after=4)],
            "c": [Call(after=0.5)],
        }
    )
    stream = await gw.executor.open_stream(["a", "b", "c"], REQUEST)
    assert await drain(stream) == "ab"
    assert stream.model == "c"
    assert summary(stream.attempts) == [
        ("a", 1, "provider_auth_failed"),
        ("b", 1, "provider_timeout"),
        ("c", 1, "ok"),
    ]
    assert stream.ttft_s == pytest.approx(5.5)


@virtual_time
async def test_an_empty_opening_chunk_does_not_end_failover() -> None:
    opening = (StreamChunk(),)
    gw = make({"a": [Call(chunks=opening, gap=1, breaks_with=ProviderAuthFailed())]})
    stream = await gw.executor.open_stream(["a", "b"], REQUEST)
    assert stream.model == "b"
    assert stream.ttft_s == pytest.approx(1)
    await stream.aclose()


@virtual_time
async def test_a_stream_without_any_token_is_a_failure() -> None:
    gw = make({"a": [Call(chunks=())]})
    stream = await gw.executor.open_stream(["a", "b"], REQUEST)
    assert [a.outcome for a in stream.attempts] == ["provider_unavailable"] * 2 + ["ok"]
    await stream.aclose()


@virtual_time
async def test_stream_that_never_starts_is_cut_off_at_the_deadline() -> None:
    gw = make({"a": [Call(after=HANG)]}, deadline_s=5)
    with pytest.raises(AllProvidersFailed):
        await gw.executor.open_stream(["a"], REQUEST)
    assert now() == pytest.approx(5)
    assert gw.provider.open_streams == 0


@virtual_time
async def test_the_deadline_does_not_limit_a_stream_that_has_started() -> None:
    gw = make({"a": [Call(after=4, gap=3)]}, deadline_s=5)
    assert await drain(await gw.executor.open_stream(["a"], REQUEST)) == "ab"
    assert now() == pytest.approx(13)


@virtual_time
async def test_a_break_after_the_first_chunk_raises_and_counts() -> None:
    broken = Call(chunks=(StreamChunk("a"),), gap=0.2, breaks_with=ProviderUnavailable())
    gw = make({"a": [broken]})
    for _ in range(3):
        assert gw.executor.breaker_states()["a"] == "closed"
        stream = await gw.executor.open_stream(["a", "b"], REQUEST)
        assert (await anext(stream)).delta == "a"
        with pytest.raises(StreamInterrupted) as caught:
            await anext(stream)
        assert summary(caught.value.attempts) == [("a", 1, "stream_interrupted")]
        assert isinstance(caught.value.__cause__, ProviderUnavailable)
        await stream.aclose()
    assert gw.telemetry.attempts == [("a", "stream_interrupted", pytest.approx(0.2))] * 3
    assert gw.provider.called == ["a"] * 3
    assert gw.executor.breaker_states()["a"] == "open"


@pytest.mark.parametrize("chunks_read", [0, 1, 2])
@virtual_time
async def test_leaving_early_closes_the_upstream_and_is_not_a_failure(chunks_read: int) -> None:
    gw = make()
    for _ in range(10):
        stream = await gw.executor.open_stream(["a"], REQUEST)
        for _ in range(chunks_read):
            await anext(stream)
        assert gw.provider.open_streams == 1
        await stream.aclose()
        assert gw.provider.open_streams == 0
        await stream.aclose()
        assert [chunk async for chunk in stream] == []
    assert gw.executor.breaker_states()["a"] == "closed"
    assert gw.telemetry.attempts == [("a", "ok", 0)] * 10


@virtual_time
async def test_cancelled_while_waiting_for_the_next_chunk() -> None:
    gw = make({"a": [Call(gap=5)]})
    for _ in range(5):
        await cancel_after(1, drain(await gw.executor.open_stream(["a"], REQUEST)))
        assert gw.provider.open_streams == 0
    assert gw.executor.breaker_states()["a"] == "closed"
    assert gw.telemetry.attempts == [("a", "ok", pytest.approx(1))] * 5


@virtual_time
async def test_a_slow_client_does_not_inflate_upstream_latency() -> None:
    gw = make({"a": [Call(gap=0.1)]})
    stream = await gw.executor.open_stream(["a"], REQUEST)
    async for _ in stream:
        await asyncio.sleep(10)
    assert stream.attempts[0].latency_s == pytest.approx(0.3)


@virtual_time
async def test_success_counts_even_if_the_reader_stops_at_the_final_chunk() -> None:
    gw = make(breaker_min_calls=2)
    for _ in range(3):
        stream = await gw.executor.open_stream(["a"], REQUEST)
        while (await anext(stream)).finish_reason is None:
            pass
        await stream.aclose()
    # With three successes on record, two failures are 40% of the calls; without them, 100%.
    gw.provider.script = {"a": [Call(ProviderUnavailable())]}
    with pytest.raises(AllProvidersFailed):
        await gw.executor.complete(["a"], REQUEST)
    assert gw.executor.breaker_states()["a"] == "closed"


@virtual_time
async def test_a_stalled_reader_does_not_hold_the_probe_slot() -> None:
    gw = make()
    await gw.trip_and_cool_down("a")
    stalled = await gw.executor.open_stream(["a"], REQUEST)
    assert gw.executor.breaker_states()["a"] == "closed"
    assert (await gw.executor.complete(["a"], REQUEST)).model == "a"
    await stalled.aclose()


# --- everything at once ---------------------------------------------------------------------


def random_call(rng: random.Random) -> Call:
    error = rng.choice(
        [
            None,
            ProviderUnavailable(),
            ProviderTimeout(),
            ProviderAuthFailed(),
            ProviderRejected(),
            ProviderRateLimited(retry_after=rng.choice([None, 0.5, 3.0, 30.0])),
        ]
    )
    breaks_with = rng.choice([None, None, ProviderUnavailable()])
    after = rng.choice([0.0, 0.05, 1.0, 6.0, HANG])
    return Call(error, after, gap=rng.choice([0.0, 0.5]), breaks_with=breaks_with)


@pytest.mark.parametrize("seed", range(60))
@virtual_time
async def test_random_failures_respect_every_limit(seed: int) -> None:
    rng = random.Random(seed)
    max_attempts, deadline_s = rng.randint(1, 4), rng.choice([2.0, 10.0, 20.0])
    gw = make(max_attempts=max_attempts, deadline_s=deadline_s, breaker_open_s=5.0)
    order = ["a", "b", "c"]
    finished: list[AttemptRecord] = []

    async def client() -> None:
        await asyncio.sleep(rng.uniform(0, 30))
        begun = now()
        try:
            if rng.random() < 0.5:
                attempts = (await gw.executor.complete(order, REQUEST)).attempts
                assert now() - begun <= deadline_s + 1e-6
            else:
                stream = await gw.executor.open_stream(order, REQUEST)
                assert now() - begun <= deadline_s + 1e-6
                assert stream.ttft_s == pytest.approx(now() - begun)
                attempts = stream.attempts
                async with contextlib.aclosing(stream):
                    async for _ in stream:
                        if rng.random() < 0.2:
                            break
            assert attempts[-1].outcome == "ok"
        except (AllProvidersFailed, ProviderRejected) as exc:
            assert now() - begun <= deadline_s + 1e-6
            attempts = exc.attempts
            assert all(a.outcome != "ok" for a in attempts)
        except StreamInterrupted as exc:
            attempts = exc.attempts
            assert attempts[-1].outcome == "stream_interrupted"
        finished.extend(attempts)
        assert [a.attempt for a in attempts] == [
            n for m in order for n in range(1, sum(a.model == m for a in attempts) + 1)
        ]
        assert [a.model for a in attempts] == sorted(a.model for a in attempts)
        assert all(n <= max_attempts for n in Counter(a.model for a in attempts).values())

    gw.provider.script = {m: [random_call(rng) for _ in range(200)] for m in order}
    await asyncio.gather(*(client() for _ in range(40)))

    assert len(gw.provider.requests) == len(finished) == len(gw.telemetry.attempts) > 0
    assert gw.provider.open_streams == 0
    # However the calls ended, no breaker may be left without a way back to closed.
    gw.provider.script = {}
    await asyncio.sleep(5)
    for model in order:
        for _ in range(10):
            assert (await gw.executor.complete([model], REQUEST)).model == model
    assert set(gw.executor.breaker_states().values()) == {"closed"}
