from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import traceback
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx
import pytest

from llmgate import errors
from llmgate.interfaces import Provider
from llmgate.providers import OpenAICompatibleProvider
from llmgate.types import Message, ProviderRequest, StreamChunk, Usage

KEY = "sk-very-secret"
REQUEST = ProviderRequest(
    "llama",
    (Message(role="system", content="Be brief."), Message(role="user", content="Hi there")),
    max_tokens=64,
    temperature=0.3,
)


def event(delta: str | None = None, finish: str | None = None, **extra: Any) -> bytes:
    choice = {"index": 0, "delta": {"content": delta}, "finish_reason": finish}
    return b"data: " + json.dumps({"choices": [choice], **extra}).encode() + b"\n\n"


ROLE = b'data: {"choices":[{"delta":{"role":"assistant","content":""},"finish_reason":null}]}\n\n'
USAGE = b'data: {"choices":[],"usage":{"prompt_tokens":11,"completion_tokens":2}}\n\n'
DONE = b"data: [DONE]\n\n"
HAPPY = [ROLE, event("Hel"), event("lo"), event(finish="stop"), USAGE, DONE]


class Body(httpx.AsyncByteStream):
    """A response body that records how far it was read, and can fail or hang at its end."""

    def __init__(self, parts: list[bytes], *, error: Exception | None = None, hang: bool = False):
        self.parts, self.error, self.hang = parts, error, hang
        self.read_to_end = self.closed = False
        self.hanging = asyncio.Event()

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for part in self.parts:
            yield part
        if self.error:
            raise self.error
        if self.hang:
            self.hanging.set()
            await asyncio.Event().wait()
        self.read_to_end = True

    async def aclose(self) -> None:
        self.closed = True


def provider_for(
    respond: Callable[[httpx.Request], httpx.Response], **options: Any
) -> OpenAICompatibleProvider:
    options.setdefault("api_key", KEY)
    return OpenAICompatibleProvider(
        "up", base_url="http://up.test/v1", transport=httpx.MockTransport(respond), **options
    )


def streaming(body: Body) -> OpenAICompatibleProvider:
    return provider_for(lambda _: httpx.Response(200, stream=body))


async def collect(provider: OpenAICompatibleProvider) -> list[StreamChunk]:
    return [chunk async for chunk in provider.stream(REQUEST)]


async def failure(provider: OpenAICompatibleProvider) -> errors.ProviderError:
    with pytest.raises(errors.ProviderError) as info:
        await provider.complete(REQUEST)
    return info.value


async def test_request_on_the_wire() -> None:
    seen: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, stream=Body(HAPPY))

    provider = provider_for(respond, connect_timeout_s=1.5, read_timeout_s=9)
    assert isinstance(provider, Provider)
    await provider.complete(REQUEST)
    assert seen[0].method == "POST"
    assert str(seen[0].url) == "http://up.test/v1/chat/completions"
    assert seen[0].headers["authorization"] == f"Bearer {KEY}"
    assert seen[0].extensions["timeout"] == {"connect": 1.5, "read": 9, "write": 9, "pool": 9}
    assert json.loads(seen[0].content) == {
        "model": "llama",
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Hi there"},
        ],
        "max_tokens": 64,
        "temperature": 0.3,
        "stream": True,
        "stream_options": {"include_usage": True},
    }


async def test_optional_request_parts() -> None:
    seen: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, stream=Body(HAPPY))

    provider = provider_for(respond, api_key=None, max_tokens_field="max_completion_tokens")
    await provider.complete(ProviderRequest("m", REQUEST.messages, 5))
    payload = json.loads(seen[0].content)
    assert "authorization" not in seen[0].headers
    assert "temperature" not in payload
    assert "max_tokens" not in payload
    assert payload["max_completion_tokens"] == 5
    with pytest.raises(ValueError, match="max_tokens_field"):
        provider_for(respond, max_tokens_field="tokens")


async def test_stream_yields_text_then_one_final_chunk() -> None:
    assert await collect(streaming(Body(HAPPY))) == [
        StreamChunk("Hel"),
        StreamChunk("lo"),
        StreamChunk(finish_reason="stop", usage=Usage(11, 2)),
    ]


async def test_stream_survives_any_network_chunking() -> None:
    raw = b"".join([b": keep-alive\n\n", *HAPPY])
    whole = await collect(streaming(Body(HAPPY)))
    for size in (1, 7, len(raw)):
        parts = [raw[i : i + size] for i in range(0, len(raw), size)]
        assert await collect(streaming(Body(parts))) == whole


async def test_complete_joins_the_stream() -> None:
    completion = await streaming(Body(HAPPY)).complete(REQUEST)
    assert (completion.text, completion.finish_reason) == ("Hello", "stop")
    assert completion.usage == Usage(11, 2)


async def test_body_is_read_past_done_so_the_connection_can_be_reused() -> None:
    body = Body([*HAPPY, b": trailing bytes\n\n"])
    await collect(streaming(body))
    assert body.read_to_end


@pytest.mark.parametrize("ending", [{"hang": True}, {"error": httpx.ReadError("reset")}])
async def test_trouble_after_done_does_not_spoil_a_finished_answer(
    ending: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("llmgate.providers.openai_compatible._EOF_WAIT_S", 0.01)
    body = Body(HAPPY, **ending)
    assert (await collect(streaming(body)))[-1].finish_reason == "stop"
    assert body.closed


async def test_missing_done_is_fine_once_a_finish_reason_arrived() -> None:
    chunks = await collect(streaming(Body(HAPPY[:-1])))
    assert chunks[-1] == StreamChunk(finish_reason="stop", usage=Usage(11, 2))


async def test_a_later_chunk_without_a_finish_reason_does_not_erase_it() -> None:
    chunks = await collect(streaming(Body([event("Hi"), event(finish="length"), event(), USAGE])))
    assert chunks[-1].finish_reason == "length"


async def test_done_without_a_finish_reason_counts_as_stop() -> None:
    chunks = await collect(streaming(Body([event("Hi"), USAGE, DONE])))
    assert chunks[-1].finish_reason == "stop"


async def test_a_cut_stream_is_an_error_and_not_a_short_answer() -> None:
    stream = streaming(Body([event("Hel")])).stream(REQUEST)
    assert (await anext(stream)).delta == "Hel"
    with pytest.raises(errors.ProviderUnavailable, match="before the answer was finished"):
        await anext(stream)


async def test_missing_usage_is_estimated_and_warned_about_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    provider = provider_for(
        lambda _: httpx.Response(200, stream=Body([event("Hello"), event(finish="length"), DONE]))
    )
    with caplog.at_level(logging.WARNING):
        first = await provider.complete(REQUEST)
        await provider.complete(REQUEST)
    assert first.usage == Usage(prompt_tokens=5, completion_tokens=2)  # 17 and 5 characters
    assert first.finish_reason == "length"
    assert len(caplog.records) == 1


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        ({"message": "boom", "type": "server_error"}, errors.ProviderUnavailable),
        ({"message": "boom", "code": 503}, errors.ProviderUnavailable),
        ({"message": "slow", "code": "429"}, errors.ProviderRateLimited),
        ({"message": "slow", "code": "rate_limit_exceeded"}, errors.ProviderRateLimited),
        ({"message": "long", "code": "context_length_exceeded"}, errors.ProviderRejected),
        ({"message": "bad", "type": "invalid_request_error"}, errors.ProviderRejected),
        ({"message": "pay", "code": "insufficient_quota"}, errors.ProviderError),
        ({"message": "odd", "code": 1302}, errors.ProviderUnavailable),
        ("plain text", errors.ProviderUnavailable),
    ],
)
async def test_error_object_inside_a_200_stream(
    error: Any, expected: type[errors.ProviderError]
) -> None:
    body = Body([event("Hel"), b"data: " + json.dumps({"error": error}).encode() + b"\n\n"])
    stream = streaming(body).stream(REQUEST)
    assert (await anext(stream)).delta == "Hel"
    with pytest.raises(errors.ProviderError) as info:
        await anext(stream)
    assert type(info.value) is expected
    assert body.closed


async def test_unreadable_event_does_not_quote_the_answer() -> None:
    error = await failure(streaming(Body([b'data: {"choices": "private words"}\n\n'])))
    assert type(error) is errors.ProviderUnavailable
    assert "private words" not in "".join(traceback.format_exception(error))


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (400, errors.ProviderRejected),
        (401, errors.ProviderAuthFailed),
        (403, errors.ProviderAuthFailed),
        (404, errors.ProviderError),
        (408, errors.ProviderTimeout),
        (409, errors.ProviderUnavailable),
        (425, errors.ProviderUnavailable),
        (429, errors.ProviderRateLimited),
        (500, errors.ProviderUnavailable),
        (504, errors.ProviderTimeout),
    ],
)
async def test_http_status_mapping(status: int, expected: type[errors.ProviderError]) -> None:
    body = {"error": {"message": f"upstream words, key {KEY}"}}
    error = await failure(
        provider_for(lambda _: httpx.Response(status, json=body, headers={"retry-after": "4"}))
    )
    assert type(error) is expected
    assert error.retry_after == 4
    # The client may read the upstream's words only when its own request was at fault.
    assert ("upstream words" in error.message) == (expected is errors.ProviderRejected)
    assert KEY not in "".join(traceback.format_exception(error))


async def test_exhausted_quota_is_not_a_rate_limit() -> None:
    body = {"error": {"message": "pay", "type": "insufficient_quota"}}
    error = await failure(provider_for(lambda _: httpx.Response(429, json=body)))
    assert type(error) is errors.ProviderError
    assert not error.retryable


async def test_error_body_that_is_not_json() -> None:
    error = await failure(provider_for(lambda _: httpx.Response(502, text="<html>")))
    assert type(error) is errors.ProviderUnavailable


@pytest.mark.parametrize(
    ("raised", "expected"),
    [
        (httpx.ConnectError("refused"), errors.ProviderUnavailable),
        (httpx.RemoteProtocolError("cut"), errors.ProviderUnavailable),
        (httpx.ConnectTimeout("slow"), errors.ProviderTimeout),
        (httpx.ReadTimeout("slow"), errors.ProviderTimeout),
    ],
)
async def test_transport_errors(raised: Exception, expected: type[errors.ProviderError]) -> None:
    def respond(_: httpx.Request) -> httpx.Response:
        raise raised

    error = await failure(provider_for(respond))
    assert type(error) is expected
    assert KEY not in "".join(traceback.format_exception(error))
    assert type(await failure(streaming(Body([event("Hel")], error=raised)))) is expected


async def test_no_retries() -> None:
    calls = 0

    def respond(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(503)

    await failure(provider_for(respond))
    assert calls == 1


async def test_closing_the_stream_closes_the_response() -> None:
    body = Body([event("Hel")], hang=True)
    stream = streaming(body).stream(REQUEST)
    await anext(stream)
    assert not body.closed
    await stream.aclose()
    assert body.closed


@pytest.mark.parametrize("method", ["stream", "complete"])
async def test_cancelling_closes_the_response(method: str) -> None:
    body = Body([event("Hel")], hang=True)
    provider = streaming(body)
    task: asyncio.Task[Any] = asyncio.create_task(
        collect(provider) if method == "stream" else provider.complete(REQUEST)
    )
    await body.hanging.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert body.closed


async def test_repr_hides_the_key_and_aclose_closes_the_pool() -> None:
    provider = streaming(Body(HAPPY))
    assert KEY not in repr(provider)
    await provider.aclose()
    with pytest.raises(RuntimeError, match="closed"):
        await provider.complete(REQUEST)


async def test_connections_are_reused_with_many_concurrent_calls() -> None:
    """One big httpx pool opens a new connection per call once more than 100 are open."""
    opened = 0
    answer = event("x", "stop") + DONE
    head = b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: %d\r\n\r\n"

    async def serve(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        nonlocal opened
        opened += 1
        with contextlib.suppress(asyncio.IncompleteReadError, ConnectionError):
            while True:
                request = (await reader.readuntil(b"\r\n\r\n")).lower()
                await reader.readexactly(int(request.split(b"content-length: ")[1].split()[0]))
                waiting.append(None)
                await everyone_is_here.wait()
                writer.write(head % len(answer) + answer)
        writer.close()

    callers = 150
    async with await asyncio.start_server(serve, "127.0.0.1", 0, backlog=callers) as server:
        port = server.sockets[0].getsockname()[1]
        provider = OpenAICompatibleProvider("up", base_url=f"http://127.0.0.1:{port}/v1")
        for _ in range(3):
            # Every call of a round is in flight before the first one is answered.
            waiting: list[None] = []
            everyone_is_here = asyncio.Event()
            calls = [asyncio.create_task(provider.complete(REQUEST)) for _ in range(callers)]
            async with asyncio.timeout(10):
                while len(waiting) < callers:  # noqa: ASYNC110 - the server fills it
                    await asyncio.sleep(0.001)
                everyone_is_here.set()
                await asyncio.gather(*calls)
        await provider.aclose()
    assert opened == callers
