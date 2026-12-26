"""Contracts between layers. Implementations live in their own packages and meet only here."""

from __future__ import annotations

from collections.abc import AsyncGenerator, Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt

from llmgate.types import (
    AttemptRecord,
    CacheOutcome,
    ChatRequest,
    Completion,
    ProviderRequest,
    RequestRecord,
    RouteDecision,
    StreamChunk,
)

Vector = npt.NDArray[np.float32]


@runtime_checkable
class Provider(Protocol):
    """One upstream API. Raises only llmgate.errors.ProviderError subclasses."""

    name: str

    async def complete(self, request: ProviderRequest) -> Completion: ...

    # A generator, not just an iterator: callers must be able to aclose() the upstream call.
    def stream(self, request: ProviderRequest) -> AsyncGenerator[StreamChunk, None]: ...

    async def aclose(self) -> None: ...


class Embedder(Protocol):
    """Turns text into L2-normalised float32 vectors, so a dot product is cosine similarity."""

    dim: int
    # Changes whenever vectors from the old and new model must not be compared.
    version: str

    async def embed(self, texts: Sequence[str]) -> Vector: ...


@dataclass(frozen=True, slots=True)
class RateDecision:
    allowed: bool
    limit: int
    remaining: int
    # Seconds until the request would succeed; 0 when allowed.
    retry_after: float = 0.0


class RateLimiter(Protocol):
    async def acquire(
        self, key: str, *, capacity: int, refill_per_s: float, cost: int = 1
    ) -> RateDecision: ...


class BudgetStore(Protocol):
    """Per-tenant spend for the current UTC day."""

    async def spent_nanousd(self, tenant: str) -> int: ...

    async def add_nanousd(self, tenant: str, amount: int) -> int: ...


@dataclass(frozen=True, slots=True)
class CacheKey:
    """partition isolates tenants, system prompts, history and parameters from each other."""

    partition: str
    text: str
    exact: str


@dataclass(frozen=True, slots=True)
class CacheHit:
    completion: Completion
    model: str
    outcome: CacheOutcome
    similarity: float
    matched_text: str


class ResponseCache(Protocol):
    def key_for(self, tenant: str, request: ChatRequest) -> CacheKey | None:
        """None when the request must not be cached."""
        ...

    async def get_exact(self, key: CacheKey) -> CacheHit | None: ...

    async def get_semantic(self, key: CacheKey, embedding: Vector) -> CacheHit | None: ...

    async def put(
        self, key: CacheKey, embedding: Vector | None, completion: Completion, model: str
    ) -> None: ...


@dataclass(frozen=True, slots=True)
class RoutingContext:
    request_id: str
    tenant: str
    text: str
    # Reused from the cache lookup so the request is embedded at most once.
    embedding: Vector | None = None


class RoutingPolicy(Protocol):
    name: str

    async def route(self, ctx: RoutingContext) -> RouteDecision: ...


class DifficultyModel(Protocol):
    """The trained router. Scores are calibrated P(only the strong model is right)."""

    version: str

    def score(self, texts: Sequence[str], embeddings: Vector) -> npt.NDArray[np.float64]: ...


class Telemetry(Protocol):
    """The only way layers report what happened. Must be cheap and must never raise."""

    def request_finished(self, record: RequestRecord) -> None: ...

    def attempt_finished(self, record: AttemptRecord) -> None: ...

    def breaker_changed(self, model: str, state: str) -> None: ...

    def cache_lookup(self, outcome: CacheOutcome, seconds: float) -> None: ...


class NullTelemetry:
    def request_finished(self, record: RequestRecord) -> None: ...

    def attempt_finished(self, record: AttemptRecord) -> None: ...

    def breaker_changed(self, model: str, state: str) -> None: ...

    def cache_lookup(self, outcome: CacheOutcome, seconds: float) -> None: ...
