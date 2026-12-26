"""A fake upstream with configurable speed and failures, for the demo, tests and load tests."""

from __future__ import annotations

import asyncio
import random
from collections import deque
from collections.abc import AsyncGenerator, Awaitable, Callable
from copy import copy
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from llmgate.errors import (
    ProviderError,
    ProviderRateLimited,
    ProviderTimeout,
    ProviderUnavailable,
)
from llmgate.providers._common import estimate_usage
from llmgate.types import Completion, ProviderRequest, StreamChunk

# One chunk is one token under the same four-characters rule estimate_usage applies.
_CHUNK_CHARS = 4

_ERRORS: dict[str, type[ProviderError]] = {
    "unavailable": ProviderUnavailable,
    "timeout": ProviderTimeout,
    "rate_limited": ProviderRateLimited,
}


class MockOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Time to first token, spread evenly over plus or minus the jitter fraction.
    latency_ms: float = Field(default=0.0, ge=0)
    latency_jitter: float = Field(default=0.0, ge=0, le=1)
    # None means the whole answer arrives at once.
    tokens_per_s: float | None = Field(default=None, gt=0)
    failure_rate: float = Field(default=0.0, ge=0, le=1)
    failure_kind: Literal["unavailable", "timeout", "rate_limited"] = "unavailable"
    # Share of calls whose connection drops partway through the answer.
    mid_stream_failure_rate: float = Field(default=0.0, ge=0, le=1)
    seed: int | None = None


@dataclass(frozen=True, slots=True)
class _Failure:
    error: ProviderError
    after_chunks: int = 0


class MockProvider:
    def __init__(
        self,
        name: str = "mock",
        *,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        **options: Any,
    ) -> None:
        """``options`` are the fields of MockOptions; an unknown one raises ValueError."""
        self.name = name
        self.options = MockOptions(**options)
        self.calls = 0
        self.streams_closed_early = 0
        self.last_request: ProviderRequest | None = None
        self._sleep = sleep
        self._rng = random.Random(self.options.seed)
        self._forced: deque[_Failure] = deque()
        rate = self.options.tokens_per_s
        self._seconds_per_token = 1 / rate if rate else 0.0

    def fail_next(self, error: ProviderError, *, times: int = 1, after_chunks: int = 0) -> None:
        """Make the next calls fail, each stream after it has sent ``after_chunks`` chunks."""
        # Copies, because callers attach state to the errors they catch.
        self._forced.extend(_Failure(copy(error), after_chunks) for _ in range(times))

    async def aclose(self) -> None:
        pass

    async def complete(self, request: ProviderRequest) -> Completion:
        chunks, finish_reason = _answer(request)
        latency, failure = self._begin(request, len(chunks))
        # One sleep instead of one per token, which keeps load tests cheap.
        sent = failure.after_chunks if failure else len(chunks)
        await self._sleep(latency + sent * self._seconds_per_token)
        if failure:
            raise failure.error
        text = "".join(chunks)
        return Completion(text, estimate_usage(request.messages, len(text)), finish_reason)

    async def stream(self, request: ProviderRequest) -> AsyncGenerator[StreamChunk, None]:
        chunks, finish_reason = _answer(request)
        latency, failure = self._begin(request, len(chunks))
        if failure:
            chunks = chunks[: failure.after_chunks]
        try:
            await self._sleep(latency)
            for index, chunk in enumerate(chunks):
                if index and self._seconds_per_token:
                    await self._sleep(self._seconds_per_token)
                yield StreamChunk(chunk)
        except (GeneratorExit, asyncio.CancelledError):
            self.streams_closed_early += 1
            raise
        if failure:
            raise failure.error
        usage = estimate_usage(request.messages, sum(map(len, chunks)))
        yield StreamChunk(finish_reason=finish_reason, usage=usage)

    def _begin(self, request: ProviderRequest, chunks: int) -> tuple[float, _Failure | None]:
        """Decide this call's latency and fate.

        Always draws the same count of numbers, before any await. So with a seed the nth call
        behaves the same whatever runs beside it, and changing one option leaves the rest alone.
        """
        self.calls += 1
        self.last_request = request
        options = self.options
        jitter, fails, drops, position = (self._rng.random() for _ in range(4))
        latency = options.latency_ms / 1000 * (1 + options.latency_jitter * (2 * jitter - 1))
        if self._forced:
            return latency, self._forced.popleft()
        if fails < options.failure_rate:
            return latency, _Failure(_ERRORS[options.failure_kind](f"{self.name}: injected"))
        if drops < options.mid_stream_failure_rate:
            error = ProviderUnavailable(f"{self.name}: injected mid-stream drop")
            return latency, _Failure(error, after_chunks=1 + int(position * (chunks - 1)))
        return latency, None


def _answer(request: ProviderRequest) -> tuple[list[str], str]:
    """The answer in token-sized chunks, and its finish reason."""
    question = next((m.content for m in reversed(request.messages) if m.role == "user"), "")
    topic = " ".join(question[:200].split()[:12])
    text = (
        f'You asked: "{topic}". This is a simulated answer from {request.upstream_model}: '
        "it has the shape and pace of a real one, but no model was run."
    )
    chunks = [text[i : i + _CHUNK_CHARS] for i in range(0, len(text), _CHUNK_CHARS)]
    if len(chunks) > request.max_tokens:
        return chunks[: request.max_tokens], "length"
    return chunks, "stop"
