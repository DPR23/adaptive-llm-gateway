from __future__ import annotations

import asyncio
import json
import sys
import traceback
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import pytest

from llmgate import errors
from llmgate.interfaces import Provider
from llmgate.providers import AnthropicProvider
from llmgate.types import Message, ProviderRequest, StreamChunk, Usage

anthropic = pytest.importorskip("anthropic")
# The SDK is built on httpx2 and refuses transports from httpx.
httpx2 = pytest.importorskip("httpx2")

KEY = "sk-ant-very-secret"
REQUEST = ProviderRequest(
    "some-model",
    (
        Message(role="system", content="Be brief."),
        Message(role="user", content="Hi"),
        Message(role="assistant", content="Hello."),
        Message(role="system", content="Be kind."),
        Message(role="user", content="Bye"),
    ),
    max_tokens=64,
    temperature=0.3,
)


@pytest.fixture(autouse=True)
def no_ambient_credentials(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for name in ("API_KEY", "AUTH_TOKEN", "PROFILE", "BASE_URL", "IDENTITY_TOKEN"):
        monkeypatch.delenv(f"ANTHROPIC_{name}", raising=False)
    monkeypatch.setenv("ANTHROPIC_CONFIG_DIR", str(tmp_path))


def sse(kind: str, **fields: Any) -> bytes:
    return f"event: {kind}\ndata: {json.dumps({'type': kind, **fields})}\n\n".encode()


def start(**usage: int) -> bytes:
    message = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "some-model",
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {"input_tokens": 10, "output_tokens": 1, **usage},
    }
    return sse("message_start", message=message)


def delta(kind: str, index: int = 0, **fields: str) -> bytes:
    return sse("content_block_delta", index=index, delta={"type": kind, **fields})


def text(value: str) -> bytes:
    return delta("text_delta", text=value)


def end(reason: str = "end_turn", **usage: int) -> bytes:
    return sse(
        "message_delta",
        delta={"stop_reason": reason, "stop_sequence": None},
        usage={"output_tokens": 7, **usage},
    ) + sse("message_stop")


HAPPY = [
    start(),
    sse("content_block_start", index=0, content_block={"type": "text", "text": ""}),
    sse("ping"),
    text("Hel"),
    text("lo"),
    sse("content_block_stop", index=0),
    end(),
]


class Body(httpx2.AsyncByteStream):  # type: ignore[name-defined, misc]
    """A response body that records whether it was closed, and can fail or hang at its end."""

    def __init__(self, parts: list[bytes], *, error: Exception | None = None, hang: bool = False):
        self.parts, self.error, self.hang = parts, error, hang
        self.closed = False
        self.hanging = asyncio.Event()

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for part in self.parts:
            yield part
        if self.error:
            raise self.error
        if self.hang:
            self.hanging.set()
            await asyncio.Event().wait()

    async def aclose(self) -> None:
        self.closed = True


def provider_for(respond: Callable[[Any], Any], **options: Any) -> AnthropicProvider:
    """The real SDK client over a fake transport, so its parsing and error classes are tested."""
    client = anthropic.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(respond))
    return AnthropicProvider("up", api_key=KEY, http_client=client, **options)


def streaming(body: Body) -> AnthropicProvider:
    headers = {"content-type": "text/event-stream"}
    return provider_for(lambda _: httpx2.Response(200, headers=headers, stream=body))


async def collect(provider: AnthropicProvider) -> list[StreamChunk]:
    return [chunk async for chunk in provider.stream(REQUEST)]


async def failure(provider: AnthropicProvider) -> errors.ProviderError:
    with pytest.raises(errors.ProviderError) as info:
        await provider.complete(REQUEST)
    return info.value


async def test_request_on_the_wire() -> None:
    seen: list[Any] = []

    def respond(request: Any) -> Any:
        seen.append(request)
        return httpx2.Response(200, stream=Body(HAPPY))

    provider = provider_for(respond, connect_timeout_s=1.5, read_timeout_s=9)
    assert isinstance(provider, Provider)
    await provider.complete(REQUEST)
    # No temperature: the API rejects it. System messages move to the top-level field.
    assert json.loads(seen[0].content) == {
        "model": "some-model",
        "max_tokens": 64,
        "system": "Be brief.\n\nBe kind.",
        "messages": [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello."},
            {"role": "user", "content": "Bye"},
        ],
        "stream": True,
    }
    # Read after the stream: the SDK lengthens the read timeout of a client that left it alone.
    assert seen[0].extensions["timeout"]["read"] == 9
    assert seen[0].extensions["timeout"]["connect"] == 1.5


async def test_no_system_field_without_a_system_message() -> None:
    seen: list[Any] = []

    def respond(request: Any) -> Any:
        seen.append(request)
        return httpx2.Response(200, stream=Body(HAPPY))

    request = ProviderRequest("m", (Message(role="user", content="Hi"),), 5)
    await provider_for(respond).complete(request)
    assert "system" not in json.loads(seen[0].content)


async def test_stream_and_complete() -> None:
    assert await collect(streaming(Body(HAPPY))) == [
        StreamChunk("Hel"),
        StreamChunk("lo"),
        StreamChunk(finish_reason="stop", usage=Usage(10, 7)),
    ]
    completion = await streaming(Body(HAPPY)).complete(REQUEST)
    assert (completion.text, completion.finish_reason) == ("Hello", "stop")
    assert completion.usage == Usage(10, 7)


async def test_only_text_blocks_reach_the_client() -> None:
    parts = [
        start(),
        sse(
            "content_block_start",
            index=0,
            content_block={"type": "thinking", "thinking": "", "signature": ""},
        ),
        delta("thinking_delta", thinking="hmm"),
        delta("signature_delta", signature="c2ln"),
        sse("content_block_stop", index=0),
        sse("content_block_start", index=1, content_block={"type": "text", "text": ""}),
        delta("text_delta", index=1, text="Yes."),
        end(),
    ]
    assert (await streaming(Body(parts)).complete(REQUEST)).text == "Yes."


async def test_input_tokens_include_cached_ones() -> None:
    cached = {"cache_creation_input_tokens": 100, "cache_read_input_tokens": 1000}
    chunks = await collect(streaming(Body([start(**cached), text("x"), end()])))
    assert chunks[-1].usage == Usage(1110, 7)
    # The closing event repeats cumulative input counts on some requests. They must not add up.
    parts = [start(**cached), text("x"), end(input_tokens=12, **cached)]
    assert (await collect(streaming(Body(parts))))[-1].usage == Usage(1112, 7)


@pytest.mark.parametrize(
    ("reason", "expected"),
    [
        ("end_turn", "stop"),
        ("stop_sequence", "stop"),
        ("max_tokens", "length"),
        ("model_context_window_exceeded", "length"),
        ("refusal", "content_filter"),
        ("tool_use", "tool_calls"),
        ("something_new", "something_new"),
    ],
)
async def test_stop_reasons(reason: str, expected: str) -> None:
    completion = await streaming(Body([start(), text("x"), end(reason)])).complete(REQUEST)
    assert completion.finish_reason == expected


@pytest.mark.parametrize(
    ("status", "kind", "expected"),
    [
        (400, "invalid_request_error", errors.ProviderRejected),
        (401, "authentication_error", errors.ProviderAuthFailed),
        (402, "billing_error", errors.ProviderError),
        (403, "permission_error", errors.ProviderAuthFailed),
        (404, "not_found_error", errors.ProviderError),
        (409, "conflict_error", errors.ProviderUnavailable),
        (413, "request_too_large", errors.ProviderRejected),
        (429, "rate_limit_error", errors.ProviderRateLimited),
        (500, "api_error", errors.ProviderUnavailable),
        (504, "timeout_error", errors.ProviderTimeout),
        (529, "overloaded_error", errors.ProviderUnavailable),
    ],
)
async def test_errors_map_the_same_before_and_inside_a_stream(
    status: int, kind: str, expected: type[errors.ProviderError]
) -> None:
    payload = {"type": "error", "error": {"type": kind, "message": f"upstream words {KEY}"}}
    calls = 0

    def respond(_: Any) -> Any:
        nonlocal calls
        calls += 1
        return httpx2.Response(status, json=payload, headers={"retry-after": "4"})

    before = await failure(provider_for(respond))
    assert calls == 1, "the SDK must not retry"
    assert type(before) is expected
    assert before.retry_after == 4
    # The client may read the upstream's words only when its own request was at fault.
    assert ("upstream words" in before.message) == (expected is errors.ProviderRejected)
    assert KEY not in "".join(traceback.format_exception(before))

    body = Body([start(), text("Hel"), f"event: error\ndata: {json.dumps(payload)}\n\n".encode()])
    if kind != "conflict_error":  # cannot happen to a stream that has started
        assert type(await failure(streaming(body))) is expected
        assert body.closed


async def test_spend_limit_is_not_a_rate_limit() -> None:
    details = {"error_code": "enforced_spend_limit_reached"}
    error = {"type": "rate_limit_error", "message": "limit", "details": details}
    respond = httpx2.Response(429, json={"type": "error", "error": error})
    caught = await failure(provider_for(lambda _: respond))
    assert type(caught) is errors.ProviderError
    assert not caught.retryable


@pytest.mark.parametrize(
    ("raised", "expected"),
    [
        (httpx2.ConnectError("refused"), errors.ProviderUnavailable),
        (httpx2.RemoteProtocolError("cut"), errors.ProviderUnavailable),
        (httpx2.ConnectTimeout("slow"), errors.ProviderTimeout),
        (httpx2.ReadTimeout("slow"), errors.ProviderTimeout),
    ],
)
async def test_transport_errors(raised: Exception, expected: type[errors.ProviderError]) -> None:
    def respond(_: Any) -> Any:
        raise raised

    error = await failure(provider_for(respond))
    assert type(error) is expected
    assert KEY not in "".join(traceback.format_exception(error))
    assert type(await failure(streaming(Body([start(), text("x")], error=raised)))) is expected


async def test_a_cut_or_garbled_stream_is_an_error() -> None:
    cut = await failure(streaming(Body([start(), text("Hel")])))
    assert type(cut) is errors.ProviderUnavailable
    garbled = Body([start(), b"event: message_delta\ndata: {private words\n\n"])
    error = await failure(streaming(garbled))
    assert type(error) is errors.ProviderUnavailable
    assert "private words" not in "".join(traceback.format_exception(error))


async def test_closing_the_stream_closes_the_response() -> None:
    body = Body([start(), text("Hel")], hang=True)
    stream = streaming(body).stream(REQUEST)
    await anext(stream)
    assert not body.closed
    await stream.aclose()
    assert body.closed


async def test_cancelling_closes_the_response() -> None:
    body = Body([start(), text("Hel")], hang=True)
    task = asyncio.create_task(streaming(body).complete(REQUEST))
    await body.hanging.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert body.closed


def test_missing_credentials_stop_the_start(monkeypatch: pytest.MonkeyPatch) -> None:
    # The fixture's empty config directory makes the SDK look for a profile that is not there.
    with pytest.raises(ValueError, match="login profile is unusable"):
        AnthropicProvider("up")
    monkeypatch.setattr("anthropic._client.default_credentials", lambda **_: None)
    with pytest.raises(ValueError, match="no Anthropic credentials"):
        AnthropicProvider("up")


async def test_the_sdk_finds_credentials_when_none_are_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    provider = AnthropicProvider("up")
    assert provider._client.api_key == KEY
    assert KEY not in repr(provider)
    await provider.aclose()
    assert provider._client.is_closed()


async def test_failure_to_obtain_credentials() -> None:
    def respond(_: Any) -> Any:
        raise anthropic.CredentialsError(f"bad profile {KEY}")

    error = await failure(provider_for(respond))
    assert type(error) is errors.ProviderAuthFailed
    assert KEY not in "".join(traceback.format_exception(error))


def test_missing_sdk_names_the_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "anthropic", None)
    with pytest.raises(ImportError, match=r"llmgate\[anthropic\]"):
        AnthropicProvider("up", api_key=KEY)
