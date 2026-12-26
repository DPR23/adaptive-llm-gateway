"""Runs one request against an ordered list of models: retry, fail over, stop at the deadline."""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import NoReturn, Self, TypeVar, cast

from llmgate.config import GatewayConfig, ModelConfig
from llmgate.errors import (
    AllProvidersFailed,
    CircuitOpen,
    GatewayError,
    ProviderError,
    ProviderRejected,
    ProviderTimeout,
    ProviderUnavailable,
    StreamInterrupted,
)
from llmgate.interfaces import NullTelemetry, Provider, Telemetry
from llmgate.resilience.backoff import retry_delay
from llmgate.resilience.breaker import BreakerState, CircuitBreaker, Permit, counts_as_failure
from llmgate.types import AttemptRecord, ChatRequest, Completion, ProviderRequest, StreamChunk

T = TypeVar("T")
E = TypeVar("E", bound=GatewayError)

_NO_TELEMETRY = NullTelemetry()
_EMPTY_CHUNK = StreamChunk()


class _DeadlineExceeded(ProviderTimeout):
    """Our own deadline cut the call short, as opposed to the provider reporting a timeout."""


@dataclass(slots=True)
class ExecutionResult:
    completion: Completion
    model: str
    provider: str
    attempts: list[AttemptRecord]


class StreamExecution:
    """A stream whose first chunk has arrived. Iterate it once, and always ``aclose()`` it.

    Not an async generator, because closing a generator that was never iterated runs none of its
    cleanup: a client that left before the first read would leak the upstream call.
    """

    def __init__(
        self,
        first: StreamChunk,
        upstream: AsyncGenerator[StreamChunk, None],
        permit: Permit,
        attempts: list[AttemptRecord],
        ttft_s: float,
        *,
        telemetry: Telemetry,
        clock: Callable[[], float],
    ) -> None:
        self.attempts = attempts
        self.model = attempts[-1].model
        self.provider = attempts[-1].provider
        self.ttft_s = ttft_s
        self._first: StreamChunk | None = first
        self._upstream = upstream
        self._permit = permit
        self._record = attempts[-1]
        self._telemetry = telemetry
        self._clock = clock
        self._finished = False

    def __aiter__(self) -> Self:
        return self

    async def __anext__(self) -> StreamChunk:
        if self._finished:
            raise StopAsyncIteration
        chunk, self._first = self._first, None
        if chunk is None:
            chunk = await self._pull()
        if chunk.finish_reason is not None:
            # Counted here, not when the iterator ends: many clients hang up at the final chunk.
            self._permit.success()
        return chunk

    async def aclose(self) -> None:
        """Stops the upstream call. Leaving early is not held against the model."""
        self._finish()
        await self._upstream.aclose()

    async def _pull(self) -> StreamChunk:
        try:
            return await self._timed_next()
        except ProviderError as exc:
            if counts_as_failure(exc):
                self._permit.failure()
            self._record.outcome = StreamInterrupted.code
            self._finish()
            message = f"{self.model} failed after the first token: {exc.code}"
            raise _with_attempts(StreamInterrupted(message), self.attempts) from exc
        except BaseException:
            # The normal end of the stream, or a reader that was cancelled. Neither is a failure.
            self._finish()
            raise

    async def _timed_next(self) -> StreamChunk:
        # Only the wait counts as upstream latency. The time between pulls belongs to the client.
        begun = self._clock()
        try:
            return await anext(self._upstream)
        finally:
            self._record.latency_s += self._clock() - begun

    def _finish(self) -> None:
        if not self._finished:
            self._finished = True
            self._permit.release()
            self._telemetry.attempt_finished(self._record)


class Executor:
    def __init__(
        self,
        cfg: GatewayConfig,
        providers: Mapping[str, Provider],
        telemetry: Telemetry = _NO_TELEMETRY,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        rng: random.Random | None = None,
    ) -> None:
        self._models = cfg.models
        self._settings = cfg.resilience
        self._providers = providers
        self._telemetry = telemetry
        self._clock = clock
        self._sleep = sleep
        self._rng = rng or random.Random()
        self._breakers = {alias: self._new_breaker(alias) for alias in cfg.models}

    async def complete(self, candidates: Sequence[str], request: ChatRequest) -> ExecutionResult:
        attempts: list[AttemptRecord] = []
        completion, permit = await self._first_success(candidates, request, _complete, attempts)
        permit.success()
        winner = attempts[-1]
        self._telemetry.attempt_finished(winner)
        return ExecutionResult(completion, winner.model, winner.provider, attempts)

    async def open_stream(self, candidates: Sequence[str], request: ChatRequest) -> StreamExecution:
        """Returns once the first chunk has arrived; until then, failures are retried."""
        started = self._clock()
        attempts: list[AttemptRecord] = []
        (first, upstream), permit = await self._first_success(
            candidates, request, _open_stream, attempts
        )
        permit.answering()
        return StreamExecution(
            first,
            upstream,
            permit,
            attempts,
            ttft_s=self._clock() - started,
            telemetry=self._telemetry,
            clock=self._clock,
        )

    def breaker_states(self) -> dict[str, str]:
        return {alias: breaker.state.value for alias, breaker in self._breakers.items()}

    async def _first_success(
        self,
        candidates: Sequence[str],
        request: ChatRequest,
        call: Callable[[Provider, ProviderRequest], Awaitable[T]],
        attempts: list[AttemptRecord],
    ) -> tuple[T, Permit]:
        """The permit comes back unsettled: only the caller knows when the call is over."""
        deadline = self._clock() + self._settings.deadline_s
        errors: dict[str, ProviderError] = {}
        for position, alias in enumerate(candidates):
            for attempt in range(1, self._settings.max_attempts + 1):
                if self._clock() >= deadline:
                    _raise_all_failed(errors, attempts)
                permit = self._breakers[alias].try_acquire()
                if permit is None:
                    cooldown_s = self._breakers[alias].cooldown_s
                    errors.setdefault(alias, CircuitOpen(retry_after=cooldown_s))
                    break
                try:
                    value = await self._attempt(
                        alias, attempt, request, call, permit, deadline, attempts
                    )
                    return value, permit
                except ProviderRejected as exc:
                    _with_attempts(exc, attempts)
                    raise
                except _DeadlineExceeded as exc:
                    errors[alias] = exc
                    _raise_all_failed(errors, attempts)
                except ProviderError as exc:
                    errors[alias] = exc
                delay = self._delay_before_retry(
                    errors[alias], attempts[-1], deadline, candidates[position + 1 :]
                )
                if delay is None:
                    break
                await self._sleep(delay)
        _raise_all_failed(errors, attempts)

    async def _attempt(
        self,
        alias: str,
        attempt: int,
        request: ChatRequest,
        call: Callable[[Provider, ProviderRequest], Awaitable[T]],
        permit: Permit,
        deadline: float,
        attempts: list[AttemptRecord],
    ) -> T:
        model = self._models[alias]
        record = AttemptRecord(alias, model.provider, "ok", latency_s=0.0, attempt=attempt)
        had_whole_budget = not attempts
        begun = self._clock()
        try:
            try:
                async with asyncio.timeout(deadline - begun):
                    value = await call(
                        self._providers[model.provider], _provider_request(request, model)
                    )
            except TimeoutError as exc:
                raise _DeadlineExceeded(f"{alias} did not answer before the deadline") from exc
        except ProviderError as exc:
            # A call cut short by a deadline that earlier attempts had mostly used up proves
            # nothing. Counting it would let one hanging model open the breakers of its fallbacks.
            inconclusive = isinstance(exc, _DeadlineExceeded) and not had_whole_budget
            if counts_as_failure(exc) and not inconclusive:
                permit.failure()
            else:
                permit.release()
            record.outcome = exc.code
            record.latency_s = self._clock() - begun
            attempts.append(record)
            self._telemetry.attempt_finished(record)
            raise
        except BaseException:
            # Cancelled, or a bug in an adapter. A probe that kept its slot here would leave the
            # breaker half-open for good.
            permit.release()
            raise
        record.latency_s = self._clock() - begun
        attempts.append(record)
        return value

    def _delay_before_retry(
        self,
        error: ProviderError,
        failed: AttemptRecord,
        deadline: float,
        fallbacks: Sequence[str],
    ) -> float | None:
        """None means give up on this model and move on."""
        settings = self._settings
        if not error.retryable or failed.attempt == settings.max_attempts:
            return None
        if self._breakers[failed.model].state is BreakerState.OPEN:
            return None
        delay = retry_delay(
            failed.attempt,
            base_s=settings.backoff_base_s,
            cap_s=settings.backoff_cap_s,
            remaining_s=deadline - self._clock(),
            rng=self._rng,
            retry_after=error.retry_after,
        )
        if delay is None:
            return None
        # A fallback can start now, so staying is worth only a short wait. A retry costs the pause
        # plus, most likely, as long as the last failure took: a model that hung for 30 s will
        # probably hang again, and two such calls would use up the deadline before any failover.
        too_slow = delay + failed.latency_s > settings.backoff_cap_s
        if too_slow and any(self._breakers[a].state is not BreakerState.OPEN for a in fallbacks):
            return None
        return delay

    def _new_breaker(self, alias: str) -> CircuitBreaker:
        settings = self._settings
        return CircuitBreaker(
            window=settings.breaker_window,
            min_calls=settings.breaker_min_calls,
            failure_ratio=settings.breaker_failure_ratio,
            open_s=settings.breaker_open_s,
            clock=self._clock,
            on_change=lambda state: self._telemetry.breaker_changed(alias, state.value),
        )


async def _complete(provider: Provider, request: ProviderRequest) -> Completion:
    return await provider.complete(request)


async def _open_stream(
    provider: Provider, request: ProviderRequest
) -> tuple[StreamChunk, AsyncGenerator[StreamChunk, None]]:
    # The Provider protocol promises an async generator but is typed as its supertype.
    upstream = cast(AsyncGenerator[StreamChunk, None], provider.stream(request))
    async for chunk in upstream:
        # OpenAI-style APIs open with an empty role chunk. Taking it for the first token would end
        # the chance to fail over too early and make TTFT look better than it is.
        if chunk != _EMPTY_CHUNK:
            return chunk, upstream
    raise ProviderUnavailable("the stream ended before the first token")


def _provider_request(request: ChatRequest, model: ModelConfig) -> ProviderRequest:
    return ProviderRequest(
        upstream_model=model.upstream_model,
        messages=tuple(request.messages),
        max_tokens=request.max_tokens or model.default_max_tokens,
        temperature=request.temperature,
    )


def _raise_all_failed(errors: dict[str, ProviderError], attempts: list[AttemptRecord]) -> NoReturn:
    summary = "; ".join(f"{alias}: {error.code}" for alias, error in errors.items())
    hints = [error.retry_after for error in errors.values() if error.retry_after is not None]
    failure = AllProvidersFailed(summary, retry_after=min(hints, default=None))
    raise _with_attempts(failure, attempts) from next(reversed(errors.values()), None)


def _with_attempts(error: E, attempts: list[AttemptRecord]) -> E:
    error.attempts = attempts
    return error
