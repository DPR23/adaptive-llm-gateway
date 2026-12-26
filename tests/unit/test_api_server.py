"""Behaviour that only a real server and real sockets can show: disconnects, processes, clients."""

from __future__ import annotations

import asyncio
import os
import re
import signal
import subprocess
import sys
from asyncio.subprocess import PIPE, STDOUT
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest
import uvicorn
import yaml
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from test_api import AUTH, KEY, Recorder, config

from llmgate.api import create_app
from llmgate.errors import ProviderUnavailable
from llmgate.providers.mock import MockProvider
from llmgate.routing.policies import AlwaysWeak

ROOT = Path(__file__).parents[2]
CHAT = {"messages": [{"role": "user", "content": "hi"}]}


@asynccontextmanager
async def serving(app: FastAPI) -> AsyncIterator[str]:
    """Runs an app on a free port and yields its base URL."""
    server = uvicorn.Server(uvicorn.Config(app, port=0, log_config=None, lifespan="on"))
    task = asyncio.create_task(server.serve())
    await until(lambda: server.started or task.done())
    port = server.servers[0].sockets[0].getsockname()[1]
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        await task


async def until(condition: Callable[[], bool], timeout_s: float = 5.0) -> None:
    async with asyncio.timeout(timeout_s):
        while not condition():  # noqa: ASYNC110 - polls state that has no event to wait for
            await asyncio.sleep(0.005)


class SlowUpstream(MockProvider):
    """Sends one chunk, then stays silent until the test ends."""

    def __init__(self, first_chunk_after: float = 0.0) -> None:
        super().__init__("up", tokens_per_s=0.001, latency_ms=first_chunk_after * 1000)


@asynccontextmanager
async def gateway_with(upstream: MockProvider) -> AsyncIterator[tuple[httpx.AsyncClient, Recorder]]:
    telemetry = Recorder()
    app = create_app(config(), providers={"up": upstream}, telemetry=telemetry, policy=AlwaysWeak())
    async with serving(app) as url, httpx.AsyncClient(base_url=url, headers=AUTH) as http:
        yield http, telemetry


# --- clients that leave ---------------------------------------------------------------------


async def test_a_client_that_leaves_mid_stream_stops_the_upstream() -> None:
    upstream = SlowUpstream()
    async with gateway_with(upstream) as (http, telemetry):
        async with http.stream("POST", "/v1/chat/completions", json=CHAT | {"stream": True}) as r:
            first = await anext(r.aiter_lines())
            assert first.startswith("data: ")
            assert upstream.streams_closed_early == 0
            assert telemetry.records == []

        await until(lambda: telemetry.records != [])
        assert upstream.streams_closed_early == 1
    [record] = telemetry.records
    assert (record.status, record.error_code) == (499, "cancelled")
    assert record.usage.completion_tokens > 0


@pytest.mark.parametrize("stream", [False, True])
async def test_a_client_that_leaves_before_the_answer_starts(stream: bool) -> None:
    upstream = SlowUpstream(first_chunk_after=60)
    async with gateway_with(upstream) as (http, telemetry):
        request = asyncio.create_task(
            http.post("/v1/chat/completions", json=CHAT | {"stream": stream})
        )
        await until(lambda: upstream.calls == 1)
        request.cancel()
        await until(lambda: telemetry.records != [])
    assert [(r.status, r.error_code) for r in telemetry.records] == [(499, "cancelled")]


async def test_the_upstream_connection_closes_when_the_client_leaves() -> None:
    """End to end: client -> gateway -> HTTP adapter -> upstream server, all over sockets."""
    upstream_app = FastAPI()
    hung_up = asyncio.Event()

    @upstream_app.post("/v1/chat/completions")
    async def endless(request: Request) -> StreamingResponse:
        async def body() -> AsyncIterator[str]:
            try:
                yield 'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n'
                await asyncio.sleep(60)
            finally:
                hung_up.set()

        return StreamingResponse(body())

    async with serving(upstream_app) as upstream_url:
        provider = {"kind": "openai_compatible", "base_url": f"{upstream_url}/v1"}
        telemetry = Recorder()
        app = create_app(
            config(providers={"up": provider}), telemetry=telemetry, policy=AlwaysWeak()
        )
        async with serving(app) as url, httpx.AsyncClient(base_url=url, headers=AUTH) as http:
            body = CHAT | {"stream": True}
            async with http.stream("POST", "/v1/chat/completions", json=body) as response:
                assert "hello" in await anext(response.aiter_lines())
                assert not hung_up.is_set()
            async with asyncio.timeout(5):
                await hung_up.wait()
            await until(lambda: telemetry.records != [])
    assert [r.status for r in telemetry.records] == [499]


# --- the openai client ----------------------------------------------------------------------


@pytest.fixture
async def openai_client() -> AsyncIterator[Any]:
    openai = pytest.importorskip("openai")
    async with (
        gateway_with(MockProvider("up")) as (http, _),
        openai.AsyncOpenAI(api_key=KEY, base_url=f"{http.base_url}/v1") as client,
    ):
        yield client


async def test_the_openai_client_gets_a_whole_answer(openai_client: Any) -> None:
    answer = await openai_client.chat.completions.create(
        model="auto", messages=CHAT["messages"], max_tokens=1000
    )
    assert answer.model == "small"
    assert answer.choices[0].message.content.startswith('You asked: "hi"')
    assert answer.choices[0].finish_reason == "stop"
    assert answer.usage.total_tokens > 0


async def test_the_openai_client_reads_a_stream(openai_client: Any) -> None:
    stream = await openai_client.chat.completions.create(
        model="weak", messages=CHAT["messages"], stream=True
    )
    chunks = [chunk async for chunk in stream]
    text = "".join(chunk.choices[0].delta.content or "" for chunk in chunks)
    assert text.startswith('You asked: "hi"') and text.endswith("no model was run.")
    assert chunks[-1].choices[0].finish_reason == "stop"
    assert chunks[-1].usage.completion_tokens > 0


async def test_the_openai_client_maps_our_errors_to_its_own(openai_client: Any) -> None:
    import openai

    with pytest.raises(openai.NotFoundError) as caught:
        await openai_client.chat.completions.create(model="nope", messages=CHAT["messages"])
    assert caught.value.code == "model_not_found"
    with pytest.raises(openai.AuthenticationError):
        await openai_client.with_options(api_key="wrong").models.list()
    assert "auto" in [model.id async for model in openai_client.models.list()]


async def test_the_openai_client_raises_on_a_mid_stream_failure() -> None:
    openai = pytest.importorskip("openai")
    upstream = MockProvider("up")
    upstream.fail_next(ProviderUnavailable(), after_chunks=2)
    async with (
        gateway_with(upstream) as (http, _),
        openai.AsyncOpenAI(api_key=KEY, base_url=f"{http.base_url}/v1") as client,
    ):
        stream = await client.chat.completions.create(
            model="weak", messages=CHAT["messages"], stream=True
        )
        with pytest.raises(openai.APIError, match="failed after the first token"):
            _ = [chunk async for chunk in stream]


# --- the command line -----------------------------------------------------------------------

DEMO = ROOT / "config/demo.yaml"


@asynccontextmanager
async def process(config_path: Path) -> AsyncIterator[httpx.AsyncClient]:
    """``python -m llmgate`` as its own process, with none of our settings in its environment."""
    environment = {k: v for k, v in os.environ.items() if not k.startswith("LLMGATE_")}
    command = [sys.executable, "-m", "llmgate", "--config", str(config_path), "--port", "0"]
    child = await asyncio.create_subprocess_exec(
        *command, cwd=ROOT, env=environment, stdout=PIPE, stderr=STDOUT
    )
    assert child.stdout is not None
    log = b""
    try:
        async with asyncio.timeout(60):
            while (found := re.search(rb"running on (http://[\d.:]+)", log)) is None:
                line = await child.stdout.readline()
                assert line, f"exited before serving:\n{log.decode()}"
                log += line
        headers = {"authorization": "Bearer demo-key"}
        async with httpx.AsyncClient(base_url=found[1].decode(), headers=headers) as http:
            yield http
    finally:
        if child.returncode is None:
            child.send_signal(signal.SIGTERM)
        await child.communicate()
    assert child.returncode in (0, -signal.SIGTERM)


async def assert_answers_and_notices_a_disconnect(http: httpx.AsyncClient) -> None:
    answer = await http.post("/v1/chat/completions", json=CHAT)
    assert answer.status_code == 200, answer.text
    assert answer.json()["usage"]["total_tokens"] > 0

    body = CHAT | {"stream": True, "cache": False, "model": "weak"}
    async with http.stream("POST", "/v1/chat/completions", json=body) as response:
        assert (await anext(response.aiter_lines())).startswith("data: ")

    cancelled = 'llmgate_requests_total{cache="bypass",status="499",tier="weak"}'
    async with asyncio.timeout(5):
        while cancelled not in (metrics := (await http.get("/metrics")).text):
            pass
    assert f"{cancelled} 1.0" in metrics
    # Two requests, two records: nothing was counted twice or left out.
    totals = re.findall(r"^llmgate_requests_total\{.*\} (.*)$", metrics, re.MULTILINE)
    assert sum(map(float, totals)) == 2


async def test_the_command_line_serves_a_config(tmp_path: Path) -> None:
    settings = yaml.safe_load(DEMO.read_text(encoding="utf-8"))
    settings |= {"embedder": "hash", "routing": {"policy": "always_weak"}}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(settings), encoding="utf-8")
    async with process(path) as http:
        await assert_answers_and_notices_a_disconnect(http)


@pytest.mark.model
@pytest.mark.skipif(
    not (ROOT / "models/all-MiniLM-L6-v2/model.onnx").exists(),
    reason="needs the embedding model",
)
async def test_the_demo_config_runs_as_it_is() -> None:
    async with process(DEMO) as http:
        await assert_answers_and_notices_a_disconnect(http)


def test_a_bad_config_is_one_readable_error(tmp_path: Path) -> None:
    result = subprocess.run(
        [sys.executable, "-m", "llmgate", "--config", str(tmp_path / "absent.yaml")],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert "absent.yaml" in result.stderr
    assert "Traceback" not in result.stderr
