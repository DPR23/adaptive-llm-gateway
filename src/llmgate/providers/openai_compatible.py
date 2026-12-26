"""Adapter for any server that speaks the OpenAI chat-completions protocol."""

from __future__ import annotations

import asyncio
import itertools
import logging
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import suppress
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ValidationError, field_validator

from llmgate.errors import ProviderError, ProviderRejected, ProviderTimeout, ProviderUnavailable
from llmgate.providers._common import (
    collect,
    error_class,
    parse_retry_after,
    rejection_detail,
)
from llmgate.providers._sse import iter_events
from llmgate.tokens import estimate_usage
from llmgate.types import Completion, ProviderRequest, StreamChunk, Usage

logger = logging.getLogger(__name__)

_EOF_WAIT_S = 0.25

# Together these allow 1,000 concurrent calls per provider. One pool of that size works badly: httpx
# stops reusing connections once more than max_keepalive_connections are open, busy ones included,
# and with that limit raised it scans every connection on each call.
_POOLS = 10
_CONNECTIONS_PER_POOL = 100

_QUOTA_EXHAUSTED = "insufficient_quota"
_STATUS_BY_NAME = {
    _QUOTA_EXHAUSTED: 429,
    "rate_limit_exceeded": 429,
    "invalid_request_error": 400,
    "context_length_exceeded": 400,
}


class _Error(BaseModel):
    message: str = ""
    code: int | str | None = None
    type: str | None = None

    @property
    def status(self) -> int:
        """An error inside a 200 stream has no HTTP status of its own: read one from its fields."""
        for name in (str(self.code), str(self.type)):
            if name in _STATUS_BY_NAME:
                return _STATUS_BY_NAME[name]
            if name.isdecimal() and 400 <= int(name) <= 599:
                return int(name)
        return 500


class _Delta(BaseModel):
    content: str | None = None


class _Choice(BaseModel):
    delta: _Delta | None = None
    finish_reason: str | None = None


class _Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0


class _Event(BaseModel):
    choices: list[_Choice] = []
    usage: _Usage | None = None
    error: _Error | None = None

    @field_validator("error", mode="before")
    @classmethod
    def _accept_bare_string(cls, value: Any) -> Any:
        return {"message": value} if isinstance(value, str) else value


class OpenAICompatibleProvider:
    def __init__(
        self,
        name: str,
        *,
        base_url: str,
        api_key: str | None = None,
        connect_timeout_s: float = 2.0,
        read_timeout_s: float = 30.0,
        max_tokens_field: Literal["max_tokens", "max_completion_tokens"] = "max_tokens",
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        """``max_tokens_field``: some hosted models accept only ``max_completion_tokens``."""
        if max_tokens_field not in ("max_tokens", "max_completion_tokens"):
            raise ValueError(f"unknown max_tokens_field {max_tokens_field!r}")
        self.name = name
        self._api_key = api_key
        self._max_tokens_field = max_tokens_field
        self._warned_no_usage = False
        # Shared, because loading the certificates takes longer than everything else here.
        tls = httpx.create_ssl_context()
        self._clients = [
            httpx.AsyncClient(
                base_url=base_url,
                headers={"Authorization": f"Bearer {api_key}"} if api_key else None,
                timeout=httpx.Timeout(read_timeout_s, connect=connect_timeout_s),
                limits=httpx.Limits(
                    max_connections=_CONNECTIONS_PER_POOL,
                    max_keepalive_connections=_CONNECTIONS_PER_POOL,
                ),
                verify=tls,
                transport=transport,
            )
            for _ in range(_POOLS)
        ]
        self._next_client = itertools.cycle(self._clients)

    async def aclose(self) -> None:
        for client in self._clients:
            await client.aclose()

    async def complete(self, request: ProviderRequest) -> Completion:
        return await collect(self.stream(request))

    async def stream(self, request: ProviderRequest) -> AsyncGenerator[StreamChunk, None]:
        finish_reason: str | None = None
        usage: Usage | None = None
        chars = 0
        done = False
        try:
            async with next(self._next_client).stream(
                "POST", "chat/completions", json=self._payload(request)
            ) as response:
                if not response.is_success:
                    await response.aread()
                    raise self._http_error(response)
                events = iter_events(response.aiter_bytes())
                async for event in events:
                    if event == "[DONE]":
                        done = True
                        await _read_to_eof(events)
                        break
                    parsed = self._parse(event)
                    if parsed.error is not None:
                        raise self._error(parsed.error.status, parsed.error)
                    if parsed.usage is not None:
                        usage = Usage(parsed.usage.prompt_tokens, parsed.usage.completion_tokens)
                    for choice in parsed.choices[:1]:
                        finish_reason = choice.finish_reason or finish_reason
                        # The opening chunk carries only a role. Passing it on would count as the
                        # first token and end the caller's chance to fail over.
                        if choice.delta is not None and choice.delta.content:
                            chars += len(choice.delta.content)
                            yield StreamChunk(choice.delta.content)
        except httpx.TimeoutException as exc:
            raise ProviderTimeout(f"{self.name}: {type(exc).__name__}") from exc
        except httpx.HTTPError as exc:
            raise ProviderUnavailable(f"{self.name}: {type(exc).__name__}") from exc

        # Without either marker the connection was cut, and a cut answer must not pass for a
        # finished one: it would be cached.
        if not done and finish_reason is None:
            raise ProviderUnavailable(f"{self.name}: stream ended before the answer was finished")
        # Held back until now because servers send usage after the finish reason.
        yield StreamChunk(
            finish_reason=finish_reason or "stop",
            usage=usage or self._estimated_usage(request, chars),
        )

    def _payload(self, request: ProviderRequest) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": request.upstream_model,
            "messages": [{"role": m.role, "content": m.content} for m in request.messages],
            self._max_tokens_field: request.max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        return payload

    def _parse(self, event: str) -> _Event:
        try:
            return _Event.model_validate_json(event)
        except ValidationError:
            # Not chained: the validation error quotes the answer text, which must stay out of logs.
            raise ProviderUnavailable(f"{self.name}: unreadable stream event") from None

    def _http_error(self, response: httpx.Response) -> ProviderError:
        try:
            error = _Event.model_validate_json(response.content).error
        except ValidationError:
            error = None
        return self._error(
            response.status_code, error, parse_retry_after(response.headers.get("retry-after"))
        )

    def _error(
        self, status: int, error: _Error | None, retry_after: float | None = None
    ) -> ProviderError:
        if error is not None and _QUOTA_EXHAUSTED in (error.code, error.type):
            # Sent as a 429, but it lasts until someone pays: waiting and retrying cannot help.
            return ProviderError(f"{self.name}: upstream quota exhausted (HTTP {status})")
        kind = error_class(status)
        message = f"{self.name}: upstream error {status}"
        # Only a rejection concerns the client, so only then does the upstream's text go in.
        if kind is ProviderRejected and error is not None and error.message:
            message += f": {rejection_detail(error.message, self._api_key)}"
        return kind(message, retry_after=retry_after)

    def _estimated_usage(self, request: ProviderRequest, chars: int) -> Usage:
        """For servers that ignore include_usage. Zero would let the traffic escape its budget."""
        if not self._warned_no_usage:
            self._warned_no_usage = True
            logger.warning("%s reports no token usage; costs are estimates", self.name)
        return estimate_usage(request.messages, chars)


async def _read_to_eof(events: AsyncIterator[str]) -> None:
    """httpx reuses a connection only if its response was read to the end, past ``[DONE]``."""
    with suppress(TimeoutError, httpx.HTTPError):
        async with asyncio.timeout(_EOF_WAIT_S):
            async for _ in events:
                pass
