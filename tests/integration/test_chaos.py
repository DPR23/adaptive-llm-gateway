"""Upstreams that break, clients that leave and shutdowns, all under load and over real sockets.

Whatever breaks, every request must end, be recorded exactly once, be charged for what it used, and
leave no task or connection behind.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import AsyncIterator, Callable, Iterable
from contextlib import asynccontextmanager
from typing import Any

import httpx
import pytest
import uvicorn

from llmgate.api import create_app
from llmgate.config import GatewayConfig
from llmgate.observability.metrics import PrometheusTelemetry
from llmgate.routing.policies import AlwaysWeak
from llmgate.types import RequestRecord

KEY = "test-key"
TENANT = "acme"
WORDS = ["never ", "gonna ", "give ", "you ", "up"]
ANSWER = "".join(WORDS)


# --- the parts ------------------------------------------------------------------------------


def _event(delta: str, **more: Any) -> bytes:
    choice = {"index": 0, "delta": {"content": delta}, "finish_reason": None} | more
    return b"data: " + json.dumps({"choices": [choice]}).encode() + b"\n\n"


class Upstream:
    """An OpenAI-compatible server on a real socket, with one fault at a time."""

    def __init__(self) -> None:
        self.fault = "none"
        self.calls = 0
        self.busy = 0
        # Set to let streams go on after their first word.
        self.flowing = asyncio.Event()
        self.flowing.set()

    async def serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            while head := (await reader.readuntil(b"\r\n\r\n")).lower():
                length = int(head.partition(b"content-length:")[2].split(b"\r\n")[0])
                await reader.readexactly(length)
                self.calls += 1
                self.busy += 1
                try:
                    # Reading notices when the gateway hangs up, whatever the answer waits for.
                    hung_up = asyncio.create_task(reader.read(1))
                    answer = asyncio.create_task(self._answer(writer))
                    await asyncio.wait({hung_up, answer}, return_when=asyncio.FIRST_COMPLETED)
                    answer.cancel()
                    # The connection stays usable only if the whole answer went out first.
                    if hung_up.done() or answer.cancelled() or not await answer:
                        return
                finally:
                    self.busy -= 1
                    hung_up.cancel()
                    await asyncio.wait({hung_up})
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            writer.close()

    async def _answer(self, writer: asyncio.StreamWriter) -> bool:
        """True when the connection may carry another request."""
        if self.fault == "hangs":
            await asyncio.sleep(3600)
        if self.fault == "closes":
            return False
        if self.fault == "is not HTTP":
            writer.write(b"\x00\xff" * 500)
            return False
        if self.fault == "is down":
            writer.write(b"HTTP/1.1 503 Service Unavailable\r\ncontent-length: 0\r\n\r\n")
            return True
        writer.write(b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n")
        writer.write(b"connection: close\r\n\r\n")
        if self.fault == "sends garbage":
            writer.write(b"data: {]\xff\n\n" * 3)
            return False
        writer.write(_event(WORDS[0]))
        await self.flowing.wait()
        if self.fault == "drops mid-stream":
            writer.write(_event(WORDS[1]))
            return False
        for word in WORDS[1:]:
            writer.write(_event(word))
        writer.write(_event("", finish_reason="stop") + b"data: [DONE]\n\n")
        return False


@asynccontextmanager
async def upstream_server(
    read_timeout_s: float = 5,
) -> AsyncIterator[tuple[Upstream, dict[str, Any]]]:
    """The server, and the provider config that points to it."""
    upstream = Upstream()
    server = await asyncio.start_server(upstream.serve, "127.0.0.1", 0, backlog=1000)
    port = server.sockets[0].getsockname()[1]
    try:
        yield (
            upstream,
            {
                "kind": "openai_compatible",
                "base_url": f"http://127.0.0.1:{port}/v1",
                "read_timeout_s": read_timeout_s,
            },
        )
    finally:
        server.close()


class Recorder(PrometheusTelemetry):
    def __init__(self) -> None:
        super().__init__()
        self.records: list[RequestRecord] = []

    def request_finished(self, record: RequestRecord) -> None:
        super().request_finished(record)
        self.records.append(record)


def config(providers: dict[str, Any], **changes: Any) -> GatewayConfig:
    """Two weak models, the second as the fallback of the first."""

    def model(provider: str, tier: str) -> dict[str, Any]:
        price = {"input_usd_per_mtok": 1, "output_usd_per_mtok": 1}
        return {"provider": provider, "upstream_model": "m", "tier": tier} | price

    names = list(providers)
    first, last = names[0], names[-1]
    tenant = {
        "api_key_sha256": hashlib.sha256(KEY.encode()).hexdigest(),
        "requests_per_minute": 1_000_000,
        "burst": 10_000,
        "daily_budget_usd": 1,
    }
    base = {
        "providers": providers,
        "models": {
            "first": model(first, "weak"),
            "second": model(last, "weak"),
            "large": model(last, "strong"),
        },
        "tenants": {TENANT: tenant | changes.pop("tenant", {})},
        "resilience": {"backoff_base_s": 0.001, "breaker_open_s": 0.05},
        "embedder": "hash",
    }
    return GatewayConfig.model_validate(base | changes)


class Gateway:
    """A gateway behind a real server, a client for it, and everything that must be empty later."""

    def __init__(self, cfg: GatewayConfig, *, graceful_s: float | None = None, **overrides: Any):
        self.telemetry = Recorder()
        self.app = create_app(
            cfg, telemetry=self.telemetry, **({"policy": AlwaysWeak()} | overrides)
        )
        settings = uvicorn.Config(
            self.app,
            port=0,
            log_config=None,
            lifespan="on",
            timeout_graceful_shutdown=graceful_s,  # type: ignore[arg-type]
        )
        self.server = uvicorn.Server(settings)
        self.asked: list[str] = []
        self._running: asyncio.Task[None] | None = None

    async def __aenter__(self) -> Gateway:
        self._running = asyncio.create_task(self.server.serve())
        await until(lambda: self.server.started or self._running.done())
        port = self.server.servers[0].sockets[0].getsockname()[1]
        self.http = httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{port}",
            headers={"authorization": f"Bearer {KEY}"},
            limits=httpx.Limits(max_connections=1000),
            timeout=5,
        )
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.http.aclose()
        await self.stop()

    async def stop(self) -> None:
        self.server.should_exit = True
        async with asyncio.timeout(5):
            await self._running

    @property
    def records(self) -> list[RequestRecord]:
        return self.telemetry.records

    @property
    def pipeline(self) -> Any:
        return self.app.state.gateway.pipeline

    def breaker(self, model: str) -> str:
        return self.app.state.gateway.executor.breaker_states()[model]

    async def ask(self, question: str = "", *, stream: bool = False, **body: Any) -> httpx.Response:
        """Reads the whole answer. Questions are new unless given."""
        request_id = f"r{len(self.asked)}"
        self.asked.append(request_id)
        message = {"role": "user", "content": question or f"question number {request_id}"}
        return await self.http.post(
            "/v1/chat/completions",
            json={"messages": [message], "stream": stream} | body,
            headers={"x-request-id": request_id},
        )

    async def assert_nothing_is_left(self, upstreams: Iterable[Upstream] = ()) -> None:
        """One record per request, the right charge, and no work or connection still open."""
        await until(lambda: len(self.records) >= len(self.asked))
        await self.pipeline.drain()
        assert sorted(r.request_id for r in self.records) == sorted(self.asked)
        assert self.pipeline._background == set()
        spent = await self.pipeline._budgets.spent_nanousd(TENANT)
        assert spent == sum(record.cost_nanousd for record in self.records)
        await until(lambda: all(upstream.busy == 0 for upstream in upstreams))
        for provider in self.app.state.gateway.executor._providers.values():
            for client in getattr(provider, "_clients", []):
                assert client._transport._pool._requests == []
        # uvicorn keeps one task per request in progress.
        await until(lambda: not self.server.server_state.tasks)


async def until(condition: Callable[[], bool], timeout_s: float = 5.0) -> None:
    async with asyncio.timeout(timeout_s):
        while not condition():  # noqa: ASYNC110 - polls state that has no event to wait for
            await asyncio.sleep(0.002)


@asynccontextmanager
async def gateway_with_fallback(
    read_timeout_s: float = 5, **options: Any
) -> AsyncIterator[tuple[Gateway, Upstream, Upstream]]:
    """``read_timeout_s`` is for the first upstream. Short only where a test waits for it."""
    async with (
        upstream_server(read_timeout_s) as (first, first_config),
        upstream_server() as (second, second_config),
        Gateway(config({"a": first_config, "b": second_config}), **options) as gateway,
    ):
        yield gateway, first, second


def answer_of(response: httpx.Response) -> str:
    if not response.headers["content-type"].startswith("text/event-stream"):
        return str(response.json()["choices"][0]["message"]["content"])
    events = [line[6:] for line in response.text.split("\n\n") if line]
    assert events.pop() == "[DONE]", response.text
    return "".join(json.loads(e)["choices"][0]["delta"].get("content", "") for e in events)


# --- upstreams that break -------------------------------------------------------------------


@pytest.mark.parametrize("fault", ["hangs", "closes", "is not HTTP", "is down", "sends garbage"])
async def test_no_client_notices_an_upstream_that_breaks(fault: str) -> None:
    async with gateway_with_fallback(read_timeout_s=0.2) as (gateway, first, second):
        first.fault = fault
        answers = await asyncio.gather(*(gateway.ask(stream=i % 2 == 0) for i in range(60)))
        assert [r.status_code for r in answers] == [200] * 60
        assert {answer_of(r) for r in answers} == {ANSWER}
        assert {r.headers["x-llmgate-model"] for r in answers} == {"second"}
        assert gateway.breaker("first") != "closed"
        await gateway.assert_nothing_is_left([first, second])

        # Once the upstream is well, a probe finds out and traffic returns.
        first.fault = "none"
        async with asyncio.timeout(5):
            while (await gateway.ask()).headers["x-llmgate-model"] != "first":
                pass
        assert gateway.breaker("first") == "closed"
        after = await asyncio.gather(*(gateway.ask() for _ in range(20)))
        assert {r.headers["x-llmgate-model"] for r in after} == {"first"}
        await gateway.assert_nothing_is_left([first, second])


async def test_an_upstream_that_drops_mid_stream_is_reported_and_charged() -> None:
    async with gateway_with_fallback() as (gateway, first, second):
        first.fault = "drops mid-stream"
        streams = await asyncio.gather(*(gateway.ask(stream=True) for _ in range(5)))
        # A client that waits for the whole answer can still get it from the fallback.
        wholes = await asyncio.gather(*(gateway.ask() for _ in range(5)))

        assert {answer_of(r) for r in wholes} == {ANSWER}
        for response in streams:
            *words, error = [json.loads(e[6:]) for e in response.text.split("\n\n") if e]
            assert error["error"]["code"] == "stream_interrupted"
            assert "[DONE]" not in response.text
            assert [w["choices"][0]["delta"]["content"] for w in words] == WORDS[:2]
        await gateway.assert_nothing_is_left([first, second])
        cut = [r for r in gateway.records if r.error_code == "stream_interrupted"]
        assert len(cut) == 5
        assert all(record.cost_nanousd > 0 for record in cut)


# --- clients that leave ---------------------------------------------------------------------


async def test_clients_that_leave_in_bulk_leave_nothing_behind() -> None:
    async with gateway_with_fallback() as (gateway, first, second):
        first.flowing.clear()
        requests = [
            asyncio.create_task(gateway.ask(stream=i % 2 == 0, cache=False)) for i in range(90)
        ]
        await until(lambda: first.busy == 90)
        for request in requests[:60]:
            request.cancel()
        await until(lambda: len(gateway.records) == 60)
        assert {(r.status, r.error_code) for r in gateway.records} == {(499, "cancelled")}
        await until(lambda: first.busy == 30)

        first.flowing.set()
        answers = await asyncio.gather(*requests[60:])
        assert {answer_of(r) for r in answers} == {ANSWER}
        await gateway.assert_nothing_is_left([first, second])
        # Leaving says nothing about the model.
        assert gateway.breaker("first") == "closed"


# --- shutdown -------------------------------------------------------------------------------


async def test_a_shutdown_finishes_the_requests_in_progress() -> None:
    async with gateway_with_fallback() as (gateway, first, second):
        first.flowing.clear()
        requests = [asyncio.create_task(gateway.ask(stream=i % 2 == 0)) for i in range(40)]
        await until(lambda: first.busy == 40)
        stopping = asyncio.create_task(gateway.stop())
        await until(lambda: not gateway.server.servers[0].is_serving())
        first.flowing.set()

        answers = await asyncio.gather(*requests)
        assert {answer_of(r) for r in answers} == {ANSWER}
        await stopping
        with pytest.raises(httpx.ConnectError):
            await gateway.http.get("/healthz")
        assert len(gateway.pipeline._cache) == 40
        await gateway.assert_nothing_is_left([first, second])


async def test_a_shutdown_that_runs_out_of_patience_still_records_every_request() -> None:
    async with gateway_with_fallback(graceful_s=0.05) as (gateway, first, second):
        first.flowing.clear()
        requests = [
            asyncio.create_task(gateway.ask(stream=i % 2 == 0, cache=False)) for i in range(40)
        ]
        await until(lambda: first.busy == 40)
        await gateway.stop()
        outcomes = await asyncio.gather(*requests, return_exceptions=True)
        # Streams are cut off, and those who had received nothing yet get an error.
        seen = {getattr(outcome, "status_code", type(outcome)) for outcome in outcomes}
        assert seen == {500, httpx.RemoteProtocolError}
        assert [r.status for r in gateway.records] == [499] * 40
        await gateway.assert_nothing_is_left([first, second])
