"""Data types shared by every layer. Nothing in here does I/O."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

NANOUSD_PER_USD = 1_000_000_000


class Tier(StrEnum):
    WEAK = "weak"
    STRONG = "strong"


class CacheOutcome(StrEnum):
    EXACT = "exact"
    SEMANTIC = "semantic"
    MISS = "miss"
    BYPASS = "bypass"


class Message(BaseModel):
    model_config = ConfigDict(extra="ignore")

    role: Literal["system", "user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    """The supported subset of the OpenAI chat-completions request.

    ``model`` is ``"auto"`` (let the router choose), a tier name, or a model alias from the config.
    """

    model_config = ConfigDict(extra="ignore")

    model: str = "auto"
    messages: list[Message] = Field(min_length=1)
    max_tokens: int | None = Field(default=None, ge=1)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    stream: bool = False
    # Gateway extension: false skips both cache lookup and cache store for this request.
    cache: bool = True

    @property
    def last_user_text(self) -> str:
        for message in reversed(self.messages):
            if message.role == "user":
                return message.content
        return ""


@dataclass(frozen=True, slots=True)
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass(frozen=True, slots=True)
class ProviderRequest:
    """What a provider adapter receives: already resolved to one upstream model."""

    upstream_model: str
    messages: tuple[Message, ...]
    max_tokens: int
    temperature: float | None = None


@dataclass(frozen=True, slots=True)
class Completion:
    text: str
    usage: Usage
    finish_reason: str = "stop"


@dataclass(frozen=True, slots=True)
class StreamChunk:
    """One piece of a streamed answer. The last chunk carries finish_reason and usage."""

    delta: str = ""
    finish_reason: str | None = None
    usage: Usage | None = None


@dataclass(frozen=True, slots=True)
class RouteDecision:
    tier: Tier
    policy: str
    # Estimated probability that only the strong model answers correctly; None if not scored.
    score: float | None = None
    threshold: float | None = None
    arm: str | None = None
    reason: str = ""


@dataclass(slots=True)
class AttemptRecord:
    """One call to one upstream model, including failed ones."""

    model: str
    provider: str
    outcome: str  # "ok" or a GatewayError.code
    latency_s: float
    attempt: int = 1


@dataclass(slots=True)
class RequestRecord:
    """Everything worth knowing about one finished request. Emitted exactly once per request."""

    request_id: str
    tenant: str
    requested_model: str
    status: int = 200
    stream: bool = False
    cache: CacheOutcome = CacheOutcome.MISS
    cache_similarity: float | None = None
    model: str | None = None
    provider: str | None = None
    route: RouteDecision | None = None
    usage: Usage = field(default_factory=Usage)
    cost_nanousd: int = 0
    # What the same tokens would have cost on the primary strong model.
    baseline_cost_nanousd: int = 0
    latency_s: float = 0.0
    ttft_s: float | None = None
    # Total time minus time spent waiting on upstreams: what the gateway itself added.
    overhead_s: float = 0.0
    error_code: str | None = None
    attempts: list[AttemptRecord] = field(default_factory=list)
    created_at: float = 0.0
