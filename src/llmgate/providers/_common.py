"""What the adapters share: error classification, Retry-After, token estimates."""

from __future__ import annotations

import math
import time
from collections.abc import AsyncIterable, Iterable
from datetime import UTC
from email.utils import parsedate_to_datetime

from llmgate.errors import (
    ProviderAuthFailed,
    ProviderError,
    ProviderRateLimited,
    ProviderRejected,
    ProviderTimeout,
    ProviderUnavailable,
)
from llmgate.types import Completion, Message, StreamChunk, Usage

# Matches the pool the vendor SDKs use. The httpx default (100) would cap concurrent streams.
MAX_CONNECTIONS = 1000
MAX_KEEPALIVE_CONNECTIONS = 100

_CHARS_PER_TOKEN = 4
_MAX_DETAIL_CHARS = 300

_CLASS_BY_STATUS: dict[int, type[ProviderError]] = {
    401: ProviderAuthFailed,
    403: ProviderAuthFailed,
    # Unpaid account and unknown model are faults in our setup, not in the client's request. The
    # base class says so: no retry, but another provider may still answer.
    402: ProviderError,
    404: ProviderError,
    408: ProviderTimeout,
    504: ProviderTimeout,
    # A chat completion creates nothing it could conflict with, so a 409 is a passing server state
    # (vendor SDKs retry it as a lock timeout). RFC 8470 defines 425 as "send it again".
    409: ProviderUnavailable,
    425: ProviderUnavailable,
    429: ProviderRateLimited,
}


def error_class(status: int) -> type[ProviderError]:
    if status in _CLASS_BY_STATUS:
        return _CLASS_BY_STATUS[status]
    if status >= 500:
        return ProviderUnavailable
    # Anything below 400 is an unfollowed redirect, which means base_url is wrong.
    return ProviderRejected if status >= 400 else ProviderError


def rejection_detail(message: str, secret: str | None) -> str:
    """Upstream text that is safe to show: bounded, and without our key if the server echoed it."""
    if secret:
        message = message.replace(secret, "[redacted]")
    return message[:_MAX_DETAIL_CHARS]


def parse_retry_after(value: str | None, now: float | None = None) -> float | None:
    """Seconds to wait, from either form RFC 9110 allows. None when absent or unreadable."""
    if value is None:
        return None
    try:
        seconds = float(value)
    except ValueError:
        try:
            when = parsedate_to_datetime(value)
        except ValueError:
            return None
        if when.tzinfo is None:
            when = when.replace(tzinfo=UTC)
        seconds = when.timestamp() - (time.time() if now is None else now)
    return max(0.0, seconds) if math.isfinite(seconds) else None


def estimate_usage(messages: Iterable[Message], completion_chars: int) -> Usage:
    """Roughly four characters per token: right for English prose, too low for code and CJK."""
    prompt_chars = sum(len(message.content) for message in messages)
    return Usage(
        prompt_tokens=math.ceil(prompt_chars / _CHARS_PER_TOKEN),
        completion_tokens=math.ceil(completion_chars / _CHARS_PER_TOKEN),
    )


async def collect(chunks: AsyncIterable[StreamChunk]) -> Completion:
    """Drain a stream into one answer.

    Both HTTP adapters answer non-streaming calls this way. A non-streaming upstream call stays
    silent until the whole answer exists, so read_timeout_s could not tell slow from dead.
    """
    text: list[str] = []
    last = StreamChunk()
    async for last in chunks:
        text.append(last.delta)
    # Every adapter ends a successful stream with these, and raises otherwise.
    assert last.usage is not None and last.finish_reason is not None
    return Completion("".join(text), last.usage, last.finish_reason)
