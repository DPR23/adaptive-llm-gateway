"""The HTTP surface, through ASGI. Everything behind it is real except the upstreams."""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
import numpy as np
import pytest

from llmgate.api import create_app
from llmgate.api.app import _reference_scores
from llmgate.api.routes import MAX_BODY_BYTES
from llmgate.config import GatewayConfig
from llmgate.embeddings.hashing import HashEmbedder
from llmgate.errors import ProviderRejected, ProviderUnavailable
from llmgate.interfaces import RoutingContext
from llmgate.observability.metrics import PrometheusTelemetry
from llmgate.providers.mock import MockProvider
from llmgate.routing.drift import DriftMonitor
from llmgate.routing.experiment import HoldoutExperiment
from llmgate.routing.model import RouterModel
from llmgate.routing.policies import AlwaysStrong, AlwaysWeak
from llmgate.types import RequestRecord, RouteDecision

KEY = "test-key"
AUTH = {"authorization": f"Bearer {KEY}"}
# Far longer than any test takes, so that a slow machine cannot see a breaker recover too early.
BREAKER_OPEN_S = 60


def config(**changes: Any) -> GatewayConfig:
    tenant = {"api_key_sha256": hashlib.sha256(KEY.encode()).hexdigest()}
    base: dict[str, Any] = {
        "providers": {"up": {"kind": "mock"}},
        "models": {
            "small": {
                "provider": "up",
                "upstream_model": "s",
                "tier": "weak",
                "input_usd_per_mtok": 1,
                "output_usd_per_mtok": 1,
            },
            "large": {
                "provider": "up",
                "upstream_model": "l",
                "tier": "strong",
                "input_usd_per_mtok": 10,
                "output_usd_per_mtok": 10,
            },
        },
        "tenants": {"acme": tenant | changes.pop("tenant", {})},
        "resilience": {
            "max_attempts": 1,
            "breaker_min_calls": 1,
            "breaker_open_s": BREAKER_OPEN_S,
        },
        "embedder": "hash",
    }
    return GatewayConfig.model_validate(base | changes)


class Recorder(PrometheusTelemetry):
    def __init__(self) -> None:
        super().__init__()
        self.records: list[RequestRecord] = []

    def request_finished(self, record: RequestRecord) -> None:
        super().request_finished(record)
        self.records.append(record)


class Gateway:
    """A running app, its only upstream, and the records it emitted."""

    def __init__(self, cfg: GatewayConfig, **overrides: Any) -> None:
        self.upstream = MockProvider("up")
        self.telemetry = Recorder()
        self.app = create_app(
            cfg,
            providers={"up": self.upstream},
            telemetry=self.telemetry,
            **({"policy": AlwaysWeak()} | overrides),
        )
        transport = httpx.ASGITransport(self.app, raise_app_exceptions=False)
        self.http = httpx.AsyncClient(transport=transport, base_url="http://gateway", headers=AUTH)

    async def chat(self, text: str = "hi", *, headers: Any = None, **body: Any) -> httpx.Response:
        payload = {"messages": [{"role": "user", "content": text}]} | body
        return await self.http.post("/v1/chat/completions", json=payload, headers=headers)


@asynccontextmanager
async def running(cfg: GatewayConfig | None = None, **overrides: Any) -> AsyncIterator[Gateway]:
    gateway = Gateway(cfg or config(), **overrides)
    async with gateway.app.router.lifespan_context(gateway.app), gateway.http:
        yield gateway


@pytest.fixture
async def gateway() -> AsyncIterator[Gateway]:
    async with running() as started:
        yield started


def events(response: httpx.Response) -> list[Any]:
    lines = response.text.split("\n\n")
    assert lines.pop() == ""
    assert all(line.startswith("data: ") for line in lines)
    return [data if (data := line[6:]) == "[DONE]" else json.loads(data) for line in lines]


# --- answers --------------------------------------------------------------------------------


async def test_a_json_answer_has_the_openai_shape(gateway: Gateway) -> None:
    response = await gateway.chat("hello", headers={"x-request-id": "abc-1"})
    body = response.json()

    assert response.status_code == 200
    assert body.pop("created") > 1_700_000_000
    content = body["choices"][0]["message"].pop("content")
    assert content.startswith('You asked: "hello"')
    usage = body.pop("usage")
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"] > 0
    assert body == {
        "id": "chatcmpl-abc-1",
        "object": "chat.completion",
        "model": "small",
        "choices": [{"index": 0, "message": {"role": "assistant"}, "finish_reason": "stop"}],
    }


async def test_the_headers_say_how_the_request_was_answered(gateway: Gateway) -> None:
    first = await gateway.chat()
    await gateway.app.state.gateway.pipeline.drain()
    second = await gateway.chat()
    third = await gateway.chat(cache=False)

    names = ("x-llmgate-cache", "x-llmgate-model", "x-llmgate-tier")
    assert [first.headers[n] for n in names] == ["miss", "small", "weak"]
    assert [second.headers[n] for n in names] == ["exact", "small", "weak"]
    assert [third.headers[n] for n in names] == ["bypass", "small", "weak"]
    assert first.headers["x-ratelimit-limit-requests"] == "20"
    assert first.headers["x-ratelimit-remaining-requests"] == "19"
    assert second.json()["choices"] == first.json()["choices"]


async def test_a_rephrased_question_is_answered_from_the_semantic_cache(gateway: Gateway) -> None:
    first = await gateway.chat("tell me how a bicycle gear works in simple words")
    await gateway.app.state.gateway.pipeline.drain()
    second = await gateway.chat("tell me how a bicycle gear works in simple words please")
    assert second.headers["x-llmgate-cache"] == "semantic"
    assert second.json()["choices"] == first.json()["choices"]
    assert 0.92 <= gateway.telemetry.records[1].cache_similarity < 1


async def test_a_stream_has_the_openai_shape(gateway: Gateway) -> None:
    response = await gateway.chat(stream=True)
    whole = await gateway.chat(cache=False)
    *chunks, done = events(response)

    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["x-llmgate-model"] == "small"
    assert done == "[DONE]"
    assert {(c["object"], c["model"], c["id"]) for c in chunks} == {
        ("chat.completion.chunk", "small", f"chatcmpl-{response.headers['x-request-id']}")
    }
    deltas = [c["choices"][0]["delta"] for c in chunks]
    assert deltas[0]["role"] == "assistant"
    assert not any("role" in delta for delta in deltas[1:])
    text = "".join(delta.get("content", "") for delta in deltas)
    assert text == whole.json()["choices"][0]["message"]["content"]
    assert [c["choices"][0]["finish_reason"] for c in chunks] == [None] * (len(chunks) - 1) + [
        "stop"
    ]
    assert [c["usage"] for c in chunks if "usage" in c] == [whole.json()["usage"]]


async def test_a_cached_answer_can_be_streamed(gateway: Gateway) -> None:
    whole = await gateway.chat()
    await gateway.app.state.gateway.pipeline.drain()
    response = await gateway.chat(stream=True)

    assert response.headers["x-llmgate-cache"] == "exact"
    text, last, done = events(response)
    assert text["choices"][0]["delta"] == whole.json()["choices"][0]["message"]
    assert last["usage"] == whole.json()["usage"]
    assert done == "[DONE]"
    assert gateway.upstream.calls == 1


# --- failures -------------------------------------------------------------------------------


@pytest.mark.parametrize("header", [None, "Bearer wrong", "Basic abc"])
async def test_a_stranger_is_turned_away_before_the_body_is_read(
    gateway: Gateway, header: str | None
) -> None:
    read = False

    async def body() -> AsyncIterator[bytes]:
        nonlocal read
        read = True
        yield b"{}"

    del gateway.http.headers["authorization"]
    headers = {"authorization": header} if header else {}
    response = await gateway.http.post("/v1/chat/completions", content=body(), headers=headers)

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert response.json()["error"]["code"] == "authentication_failed"
    assert not read
    assert [(r.status, r.tenant) for r in gateway.telemetry.records] == [(401, "")]


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        (b"{", "Invalid JSON"),
        (b"\xff", "Invalid JSON"),
        (b'{"messages":[]}', "messages: "),
        (b'{"messages":[{"role":"robot","content":"secret"}]}', "messages.0.role: "),
        (b'{"messages":[{"role":"user","content":"secret"}],"temperature":9}', "temperature: "),
    ],
)
async def test_an_invalid_body_is_a_400_that_names_the_field(
    gateway: Gateway, body: bytes, expected: str
) -> None:
    response = await gateway.http.post("/v1/chat/completions", content=body)
    error = response.json()["error"]

    assert response.status_code == 400
    assert error["message"].startswith(expected)
    assert (error["type"], error["code"]) == ("invalid_request_error", "invalid_request")
    assert "secret" not in response.text
    assert response.headers["x-request-id"]
    assert [(r.status, r.tenant) for r in gateway.telemetry.records] == [(400, "acme")]


async def test_an_oversized_body_is_refused_without_reading_all_of_it(gateway: Gateway) -> None:
    sent = 0

    async def body() -> AsyncIterator[bytes]:
        nonlocal sent
        for _ in range(100):
            sent += 1
            yield b" " * (MAX_BODY_BYTES // 4)

    response = await gateway.http.post("/v1/chat/completions", content=body())
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "request_too_large"
    assert sent <= 6
    assert [r.status for r in gateway.telemetry.records] == [413]


async def test_an_unknown_model_is_a_404(gateway: Gateway) -> None:
    response = await gateway.chat(model="gpt-nope")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "model_not_found"
    assert [r.status for r in gateway.telemetry.records] == [404]


async def test_a_rate_limited_client_is_told_when_to_come_back() -> None:
    async with running(config(tenant={"burst": 1, "requests_per_minute": 60})) as gateway:
        assert (await gateway.chat()).status_code == 200
        response = await gateway.chat()
    assert response.status_code == 429
    assert response.json()["error"]["type"] == "rate_limit_error"
    # Just under a second remains. Rounding down would invite the client back too early.
    assert response.headers["retry-after"] == "1"
    assert response.headers["x-ratelimit-remaining-requests"] == "0"


async def test_a_spent_budget_is_a_402() -> None:
    async with running(config(tenant={"daily_budget_usd": 0})) as gateway:
        response = await gateway.chat()
    assert response.status_code == 402
    assert response.json()["error"]["code"] == "budget_exceeded"
    assert gateway.upstream.calls == 0


async def test_an_escalation_to_strong_shows_in_the_headers(gateway: Gateway) -> None:
    gateway.upstream.fail_next(ProviderUnavailable())
    response = await gateway.chat()
    assert response.status_code == 200
    assert response.headers["x-llmgate-tier"] == "strong"
    assert response.json()["model"] == response.headers["x-llmgate-model"] == "large"


async def test_a_strong_outage_is_a_503_that_names_the_tier() -> None:
    async with running(policy=AlwaysStrong()) as gateway:
        gateway.upstream.fail_next(ProviderUnavailable("tcp 10.0.0.7 refused"))
        response = await gateway.chat()
    assert response.status_code == 503
    assert response.headers["x-llmgate-tier"] == "strong"
    assert "x-llmgate-model" not in response.headers
    assert response.json()["error"]["type"] == "server_error"
    assert "10.0.0.7" not in response.text


async def test_an_upstream_rejection_is_the_clients_to_fix(gateway: Gateway) -> None:
    gateway.upstream.fail_next(ProviderRejected("context too long"))
    response = await gateway.chat()
    assert response.status_code == 400
    assert response.json()["error"]["message"] == "context too long"


@pytest.mark.parametrize("stream", [False, True])
async def test_an_unexpected_exception_leaks_nothing(
    caplog: pytest.LogCaptureFixture, stream: bool
) -> None:
    class Broken:
        name = "broken"

        async def route(self, ctx: RoutingContext) -> RouteDecision:
            raise RuntimeError(f"cannot route {ctx.text}")

    async with running(policy=Broken()) as gateway:
        response = await gateway.chat("my secret", stream=stream)
    assert response.status_code == 500
    assert response.json()["error"] == {
        "message": "internal error",
        "type": "server_error",
        "param": None,
        "code": "internal_error",
    }
    assert "unhandled RuntimeError" in caplog.text and "in route" in caplog.text
    assert "my secret" not in caplog.text
    assert [r.status for r in gateway.telemetry.records] == [500]


async def test_a_failure_mid_stream_becomes_an_error_event_without_done(gateway: Gateway) -> None:
    gateway.upstream.fail_next(ProviderUnavailable(), after_chunks=2)
    response = await gateway.chat(stream=True)
    first, second, failure = events(response)

    assert response.status_code == 200
    assert first["choices"] and second["choices"]
    assert failure["error"]["code"] == "stream_interrupted"
    [record] = gateway.telemetry.records
    assert (record.status, record.error_code) == (502, "stream_interrupted")


@pytest.mark.parametrize("blocked_on", ["http.response.start", "http.response.body"])
async def test_a_client_that_leaves_while_we_are_sending_still_stops_the_upstream(
    gateway: Gateway, blocked_on: str
) -> None:
    """Here the cancellation lands in ``send``, so the stream itself never notices it."""
    body = json.dumps({"stream": True, "messages": [{"role": "user", "content": "hi"}]}).encode()
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "method": "POST",
        "path": "/v1/chat/completions",
        "query_string": b"",
        "headers": [(b"authorization", AUTH["authorization"].encode())],
    }
    inbox = [{"type": "http.request", "body": body, "more_body": False}]
    blocked = asyncio.Event()

    async def receive() -> Any:
        if inbox:
            return inbox.pop()
        await blocked.wait()
        return {"type": "http.disconnect"}

    async def send(message: Any) -> None:
        if message["type"] == blocked_on:
            blocked.set()
            await asyncio.Event().wait()

    await gateway.app(scope, receive, send)
    assert gateway.upstream.streams_closed_early == 1
    assert [r.status for r in gateway.telemetry.records] == [499]


async def test_unknown_paths_and_methods_use_the_same_envelope(gateway: Gateway) -> None:
    missing = await gateway.http.get("/v1/embeddings")
    wrong_method = await gateway.http.get("/v1/chat/completions")
    assert (missing.status_code, missing.json()["error"]["code"]) == (404, "not_found")
    assert wrong_method.status_code == 405
    assert wrong_method.json()["error"]["code"] == "method_not_allowed"
    assert wrong_method.headers["allow"] == "POST"


# --- request ids ----------------------------------------------------------------------------


@pytest.mark.parametrize("unsafe", ["", "a b", "a\tb", "x" * 65, "é", "a/b", '"}{"'])
async def test_an_unsafe_request_id_is_replaced(gateway: Gateway, unsafe: str) -> None:
    response = await gateway.chat(headers={"x-request-id": unsafe.encode("latin-1")})
    request_id = response.headers["x-request-id"]
    assert len(request_id) == 32 and request_id.isalnum()
    assert gateway.telemetry.records[0].request_id == request_id


async def test_a_safe_request_id_is_kept(gateway: Gateway) -> None:
    response = await gateway.chat(headers={"x-request-id": "trace-1.a_B"})
    assert response.headers["x-request-id"] == "trace-1.a_B"


async def test_a_client_cannot_choose_its_experiment_arm_through_the_request_id() -> None:
    policy = HoldoutExperiment(AlwaysWeak(), holdout_fraction=0.5, seed="s")
    async with running(config(tenant={"burst": 60}), policy=policy) as gateway:
        for _ in range(60):
            response = await gateway.chat(cache=False, headers={"x-request-id": "same"})
            assert response.headers["x-request-id"] == "same"
    records = gateway.telemetry.records
    assert {record.request_id for record in records} == {"same"}
    # The chance that 60 fair draws all land in one arm is 2 ** -59.
    assert {record.route.arm for record in records if record.route} == {"holdout", "always_weak"}


# --- other endpoints ------------------------------------------------------------------------


async def test_models_lists_the_aliases_and_the_special_names(gateway: Gateway) -> None:
    body = (await gateway.http.get("/v1/models")).json()
    assert [entry["id"] for entry in body["data"]] == ["auto", "weak", "strong", "small", "large"]

    del gateway.http.headers["authorization"]
    refused = await gateway.http.get("/v1/models")
    assert refused.status_code == 401
    assert refused.json()["error"]["code"] == "authentication_failed"


async def test_readiness_follows_the_breakers_and_recovers_without_traffic(
    gateway: Gateway, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert (await gateway.http.get("/readyz")).status_code == 200

    gateway.upstream.fail_next(ProviderUnavailable())
    await gateway.chat(model="large")
    response = await gateway.http.get("/readyz")
    assert response.status_code == 503
    assert response.json() == {
        "status": "unavailable",
        "breakers": {"small": "closed", "large": "open"},
    }
    assert (await gateway.http.get("/healthz")).status_code == 200

    # An unready replica receives no requests, so time alone has to bring it back.
    breaker = gateway.app.state.gateway.executor._breakers["large"]
    later = breaker._clock() + BREAKER_OPEN_S
    monkeypatch.setattr(breaker, "_clock", lambda: later)
    assert (await gateway.http.get("/readyz")).status_code == 200


async def test_metrics_show_every_breaker_even_before_any_traffic(gateway: Gateway) -> None:
    response = await gateway.http.get("/metrics")
    assert response.headers["content-type"].startswith("text/plain")
    assert 'llmgate_breaker_state{model="small"} 0.0' in response.text
    assert 'llmgate_breaker_state{model="large"} 0.0' in response.text

    gateway.upstream.fail_next(ProviderUnavailable())
    await gateway.chat(model="large")
    text = (await gateway.http.get("/metrics")).text
    assert 'llmgate_breaker_state{model="large"} 2.0' in text
    assert 'llmgate_requests_total{cache="miss",status="503",tier="strong"} 1.0' in text


async def test_the_demo_page_is_served_only_when_the_config_asks_for_it(gateway: Gateway) -> None:
    assert (await gateway.http.get("/")).status_code == 404
    async with running(config(demo_page=True)) as demo:
        page = await demo.http.get("/")
    assert page.status_code == 200
    assert page.headers["content-type"].startswith("text/html")
    assert "/v1/chat/completions" in page.text


# --- lifecycle ------------------------------------------------------------------------------


async def test_shutdown_waits_for_pending_cache_writes() -> None:
    class SlowCache:
        stored = 0

        def __getattr__(self, name: str) -> Any:
            return getattr(real, name)

        async def put(self, *args: Any) -> None:
            await asyncio.sleep(0.02)
            self.stored += 1

    async with running() as other:
        real = other.app.state.gateway.pipeline._cache
        cache = SlowCache()
        async with running(cache=cache) as gateway:
            await gateway.chat()
            assert cache.stored == 0
        assert cache.stored == 1


async def test_the_app_closes_the_providers_it_built_and_only_those(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    closed: list[str] = []

    async def aclose(self: MockProvider) -> None:
        closed.append(self.name)

    monkeypatch.setattr(MockProvider, "aclose", aclose)
    async with running():
        pass
    assert closed == []

    app = create_app(config(), policy=AlwaysWeak(), embedder=HashEmbedder())
    async with app.router.lifespan_context(app):
        assert closed == []
    assert closed == ["up"]


def router_model(histogram: list[float], size: int) -> RouterModel:
    return RouterModel(
        version="test",
        embedder_version=HashEmbedder().version,
        weights=np.zeros(384),
        intercept=0.0,
        calibration=(1.0, 0.0),
        default_threshold=0.5,
        reference_histogram=histogram,
        reference_size=size,
    )


def test_the_drift_reference_has_the_shape_and_size_of_the_held_out_scores() -> None:
    histogram = [0.4, 0.25, 0.15, 0.1, 0.05, 0.03, 0.01, 0.01, 0.0, 0.0]
    reference = _reference_scores(router_model(histogram, 3000))
    assert len(reference) == 3000
    monitor = DriftMonitor(reference, window=1000)
    rng = random.Random(1)
    for bin_index in rng.choices(range(10), weights=histogram, k=1000):
        monitor.observe((bin_index + rng.random()) / 10)
    psi = monitor.psi()
    assert psi is not None and psi < monitor.alert_threshold

    for _ in range(1000):
        monitor.observe(rng.random())
    psi = monitor.psi()
    assert psi is not None and psi > 10 * monitor.alert_threshold


async def test_the_learned_router_feeds_the_drift_gauges(monkeypatch: pytest.MonkeyPatch) -> None:
    model = router_model([0.5, 0.5], 100)
    monkeypatch.setattr(RouterModel, "load", lambda path: model)
    async with running(policy=None) as gateway:
        await gateway.chat()
        assert "llmgate_router_drift_psi NaN" in (await gateway.http.get("/metrics")).text
        drift = gateway.app.state.gateway.drift
        for _ in range(999):
            drift.observe(0.5)
        text = (await gateway.http.get("/metrics")).text
    # The window is only full because the request itself was observed too.
    values = dict(line.rsplit(" ", 1) for line in text.splitlines() if "_drift_" in line)
    assert float(values["llmgate_router_drift_psi"]) > drift.alert_threshold
    assert drift.alert_threshold in [float(v) for k, v in values.items() if k[0] != "#"]
