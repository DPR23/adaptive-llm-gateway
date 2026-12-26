"""Data types shared by every layer. Nothing in here does I/O."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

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

    @field_validator("content", mode="before")
    @classmethod
    def _join_text_parts(cls, value: Any) -> Any:
        """Many clients send plain text as ``[{"type": "text", "text": "..."}]``."""
        if not isinstance(value, list):
            return value
        if not all(isinstance(part, dict) and part.get("type") == "text" for part in value):
            raise ValueError("only text content is supported")
        return "".join(str(part.get("text", "")) for part in value)


# Parameters that change what a correct answer looks like. Ignoring one would return a wrong answer
# with status 200, so they are refused; anything else unknown is ignored.
_UNSUPPORTED = (
    "tools",
    "tool_choice",
    "functions",
    "function_call",
    "response_format",
    "stop",
    "logprobs",
    "modalities",
)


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

    @model_validator(mode="before")
    @classmethod
    def _check_openai_fields(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        # Null and false mean "not used", and some clients send every field they know.
        used = [name for name in _UNSUPPORTED if data.get(name) not in (None, False, [])]
        if data.get("n") not in (None, 1):
            used.append("n")
        if used:
            raise ValueError(f"not supported by this gateway: {', '.join(used)}")
        # OpenAI's newer name for the same limit.
        if data.get("max_tokens") is None and "max_completion_tokens" in data:
            data = {**data, "max_tokens": data["max_completion_tokens"]}
        return data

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
