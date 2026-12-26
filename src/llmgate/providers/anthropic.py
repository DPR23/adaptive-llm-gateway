"""Adapter for the Anthropic Messages API, on the official SDK (an optional dependency)."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from typing import TYPE_CHECKING, cast

from llmgate.errors import (
    ProviderAuthFailed,
    ProviderError,
    ProviderRejected,
    ProviderTimeout,
    ProviderUnavailable,
)
from llmgate.providers._common import collect, error_class, parse_retry_after, rejection_detail
from llmgate.types import Completion, ProviderRequest, StreamChunk, Usage

if TYPE_CHECKING:
    import httpx2
    from anthropic import APIStatusError
    from anthropic.types import MessageDeltaUsage, MessageParam
    from anthropic.types import Usage as MessageUsage

_FINISH_REASONS = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "max_tokens": "length",
    "model_context_window_exceeded": "length",
    "refusal": "content_filter",
    "tool_use": "tool_calls",
}

# An error event inside a stream arrives under HTTP 200, so its type stands in for the status.
_STATUS_BY_TYPE = {
    "invalid_request_error": 400,
    "authentication_error": 401,
    "billing_error": 402,
    "permission_error": 403,
    "not_found_error": 404,
    "request_too_large": 413,
    "rate_limit_error": 429,
    "timeout_error": 504,
    "overloaded_error": 529,
}


class AnthropicProvider:
    """``temperature`` is dropped: the API version the SDK speaks rejects it for every model."""

    def __init__(
        self,
        name: str,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        connect_timeout_s: float = 2.0,
        read_timeout_s: float = 30.0,
        http_client: httpx2.AsyncClient | None = None,
    ) -> None:
        """Without ``api_key`` the SDK finds credentials itself: environment, then login profile."""
        # Imported here and in stream() so the gateway runs without the package installed.
        try:
            import anthropic
        except ImportError as exc:
            raise ImportError("the SDK is missing: pip install 'llmgate[anthropic]'") from exc
        self.name = name
        try:
            self._client = anthropic.AsyncAnthropic(
                api_key=api_key,
                base_url=base_url,
                timeout=anthropic.Timeout(read_timeout_s, connect=connect_timeout_s),
                # The resilience layer owns retries. Two layers would multiply the attempts.
                max_retries=0,
                http_client=http_client,
            )
        except anthropic.CredentialsError as exc:
            raise ValueError("the Anthropic login profile is unusable") from exc
        # The SDK would only notice on the first request.
        if not (self._client.api_key or self._client.auth_token or self._client.credentials):
            raise ValueError("no Anthropic credentials: set api_key_env or ANTHROPIC_API_KEY")

    async def aclose(self) -> None:
        await self._client.close()

    async def complete(self, request: ProviderRequest) -> Completion:
        return await collect(self.stream(request))

    async def stream(self, request: ProviderRequest) -> AsyncGenerator[StreamChunk, None]:
        import anthropic

        system = "\n\n".join(m.content for m in request.messages if m.role == "system")
        turns = [
            {"role": m.role, "content": m.content} for m in request.messages if m.role != "system"
        ]
        stop_reason: str | None = None
        prompt_tokens = completion_tokens = 0
        try:
            events = await self._client.messages.create(
                model=request.upstream_model,
                max_tokens=request.max_tokens,
                system=system or anthropic.omit,
                messages=cast("list[MessageParam]", turns),
                stream=True,
            )
            async with events:
                async for event in events:
                    if event.type == "message_start":
                        prompt_tokens = _input_tokens(event.message.usage)
                    elif event.type == "content_block_delta":
                        # Thinking and tool deltas are skipped: the client never asked for them.
                        if event.delta.type == "text_delta" and event.delta.text:
                            yield StreamChunk(event.delta.text)
                    elif event.type == "message_delta":
                        stop_reason = event.delta.stop_reason or stop_reason
                        # Counts are cumulative, and input counts may be left out here.
                        prompt_tokens = max(prompt_tokens, _input_tokens(event.usage))
                        completion_tokens = event.usage.output_tokens
        except anthropic.APITimeoutError as exc:
            raise ProviderTimeout(f"{self.name}: upstream timed out") from exc
        except anthropic.APIConnectionError as exc:
            raise ProviderUnavailable(f"{self.name}: connection failed") from exc
        except anthropic.APIStatusError as exc:
            # Not chained: the SDK's message is the raw response body, which may echo the request.
            raise self._status_error(exc) from None
        except anthropic.AnthropicError as exc:
            # What is left comes from loading a login profile or exchanging its token.
            raise ProviderAuthFailed(f"{self.name}: {type(exc).__name__}") from None
        except ValueError:
            raise ProviderUnavailable(f"{self.name}: unreadable stream event") from None

        if stop_reason is None:
            raise ProviderUnavailable(f"{self.name}: stream ended before the answer was finished")
        yield StreamChunk(
            # An unfamiliar reason passes through unchanged: as "stop" it would be cached.
            finish_reason=_FINISH_REASONS.get(stop_reason, stop_reason),
            usage=Usage(prompt_tokens, completion_tokens),
        )

    def _status_error(self, exc: APIStatusError) -> ProviderError:
        status = exc.status_code
        if status < 400:
            status = _STATUS_BY_TYPE.get(exc.type or "", 500)
        if exc.error_code == "enforced_spend_limit_reached":
            # Sent as a 429, but it lasts until the monthly cap resets: a retry cannot help.
            return ProviderError(f"{self.name}: upstream spend limit reached (HTTP {status})")
        kind = error_class(status)
        message = f"{self.name}: upstream error {status}"
        if kind is ProviderRejected and exc.api_message:
            message += f": {rejection_detail(exc.api_message, self._client.api_key)}"
        return kind(message, retry_after=parse_retry_after(exc.response.headers.get("retry-after")))


def _input_tokens(usage: MessageUsage | MessageDeltaUsage) -> int:
    """``input_tokens`` leaves out whatever went through the prompt cache, so add it back."""
    return (
        (usage.input_tokens or 0)
        + (usage.cache_creation_input_tokens or 0)
        + (usage.cache_read_input_tokens or 0)
    )
