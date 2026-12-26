"""The HTTP endpoints."""

from __future__ import annotations

import asyncio
import re
import uuid
from collections.abc import Awaitable, Mapping
from dataclasses import dataclass
from typing import Any

import anyio
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.requests import ClientDisconnect
from starlette.types import Receive, Scope, Send

from llmgate.api.wire import completion_body, error_response, parse_chat_request, sse_events
from llmgate.config import GatewayConfig
from llmgate.errors import InvalidRequest
from llmgate.limits.auth import Authenticator
from llmgate.observability.logging import request_id_var
from llmgate.observability.metrics import PrometheusTelemetry
from llmgate.pipeline import AnswerStream, Call, Pipeline, RequestCancelled
from llmgate.resilience.executor import Executor
from llmgate.routing.drift import DriftMonitor
from llmgate.types import Completion, Tier

# About 250,000 tokens of English: more than most models accept, and small enough to buffer.
MAX_BODY_BYTES = 1_000_000

_SAFE_REQUEST_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")

router = APIRouter()


@dataclass(frozen=True, slots=True)
class Gateway:
    """What the endpoints need. Built at startup and kept on ``app.state.gateway``."""

    cfg: GatewayConfig
    auth: Authenticator
    pipeline: Pipeline
    executor: Executor
    telemetry: PrometheusTelemetry
    drift: DriftMonitor | None


class RequestTooLarge(InvalidRequest):
    http_status = 413
    code = "request_too_large"


class EventStreamResponse(StreamingResponse):
    """Closes the answer however the response ends."""

    media_type = "text/event-stream"

    def __init__(self, answer: AnswerStream, call: Call, headers: Mapping[str, str]) -> None:
        # Without x-accel-buffering, nginx would hold the tokens back to fill its buffer.
        no_buffering = {"cache-control": "no-cache", "x-accel-buffering": "no"}
        super().__init__(sse_events(answer, call.record), headers={**headers, **no_buffering})
        self._answer = answer

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        # Starlette cancels the sending task when the client leaves, but does not close the
        # iterator. If the task was waiting in ``send``, the upstream would go on generating.
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self._answer.aclose()


@router.post("/v1/chat/completions")
async def chat_completions(request: Request) -> Response:
    gateway: Gateway = request.app.state.gateway
    request_id = _request_id(request.headers.get("x-request-id"))
    request_id_var.set(request_id)
    headers = {"x-request-id": request_id}
    call: Call | None = None
    try:
        call = await _accept(gateway, request, request_id)
        answer = await _unless_client_leaves(request, gateway.pipeline.handle(call))
    except Exception as error:
        if call is not None:
            headers |= _outcome_headers(gateway.cfg, call)
        return error_response(error, headers)
    headers |= _outcome_headers(gateway.cfg, call)
    if isinstance(answer, Completion):
        return JSONResponse(completion_body(call.record, answer), headers=headers)
    return EventStreamResponse(answer, call, headers)


@router.get("/v1/models")
async def models(request: Request) -> dict[str, Any]:
    gateway: Gateway = request.app.state.gateway
    gateway.auth.authenticate(request.headers.get("authorization"))
    names = ["auto", *(tier.value for tier in Tier), *gateway.cfg.models]
    entries = [{"id": n, "object": "model", "created": 0, "owned_by": "llmgate"} for n in names]
    return {"object": "list", "data": entries}


@router.get("/healthz")
async def healthz() -> dict[str, str]:
    """Liveness: a failure means "restart me", so it must not depend on anything outside."""
    return {"status": "ok"}


@router.get("/readyz")
async def readyz(request: Request) -> JSONResponse:
    """Readiness: a failure means "send traffic elsewhere"."""
    gateway: Gateway = request.app.state.gateway
    states = gateway.executor.breaker_states()
    ready = all(
        any(states[alias] != "open" for alias in gateway.cfg.models_in(tier)) for tier in Tier
    )
    body = {"status": "ready" if ready else "unavailable", "breakers": states}
    return JSONResponse(body, 200 if ready else 503)


@router.get("/metrics")
async def metrics(request: Request) -> Response:
    gateway: Gateway = request.app.state.gateway
    # Breakers report only changes, so a scrape has to ask for those that never changed, and for
    # those whose cooldown ended without a request to notice it.
    for model, state in gateway.executor.breaker_states().items():
        gateway.telemetry.breaker_changed(model, state)
    if gateway.drift is not None and (psi := gateway.drift.psi()) is not None:
        gateway.telemetry.set_drift(psi, gateway.drift.alert_threshold)
    body, content_type = gateway.telemetry.render()
    return Response(body, headers={"content-type": content_type})


def _request_id(proposed: str | None) -> str:
    """The client's id, so traces join up, unless it could forge log lines or bloat storage."""
    if proposed is not None and _SAFE_REQUEST_ID.fullmatch(proposed):
        return proposed
    return uuid.uuid4().hex


async def _accept(gateway: Gateway, request: Request, request_id: str) -> Call:
    """Turn HTTP into a ``Call``. The key is checked before the body is read, so that strangers
    cannot make the gateway buffer or parse anything."""
    tenant = ""
    try:
        tenant, limits = gateway.auth.authenticate(request.headers.get("authorization"))
        chat = parse_chat_request(await _read_body(request))
    except BaseException as error:
        gateway.pipeline.reject(error, request_id=request_id, tenant=tenant)
        raise
    return gateway.pipeline.start(chat, request_id=request_id, tenant=tenant, limits=limits)


async def _read_body(request: Request) -> bytes:
    body = bytearray()
    try:
        # Counted while reading: content-length may be absent or wrong.
        async for chunk in request.stream():
            body += chunk
            if len(body) > MAX_BODY_BYTES:
                raise RequestTooLarge(f"the request body exceeds {MAX_BODY_BYTES} bytes")
    except ClientDisconnect:
        raise RequestCancelled from None
    return bytes(body)


async def _unless_client_leaves[T](request: Request, work: Awaitable[T]) -> T:
    """Cancel the work, and the upstream call with it, once nobody is waiting for the answer."""
    # Clients that time out usually retry. Without this, the abandoned call would run to the end
    # and be paid for while its replacement starts.
    with anyio.CancelScope() as scope:

        async def watch() -> None:
            while (await request.receive())["type"] != "http.disconnect":
                pass
            scope.cancel()

        watcher = asyncio.create_task(watch())
        try:
            return await work
        finally:
            watcher.cancel()
    raise RequestCancelled


def _outcome_headers(cfg: GatewayConfig, call: Call) -> dict[str, str]:
    """How the request was answered. The tier is that of the model that answered, so a client can
    see an escalation; when nothing answered, it is the tier that was tried."""
    record = call.record
    headers = {"x-llmgate-cache": record.cache.value}
    if record.model is not None:
        headers["x-llmgate-model"] = record.model
    # A cached answer can come from a model that has since been removed from the config.
    if record.model in cfg.models:
        headers["x-llmgate-tier"] = cfg.models[record.model].tier.value
    elif record.route is not None:
        headers["x-llmgate-tier"] = record.route.tier.value
    if call.rate is not None:
        headers["x-ratelimit-limit-requests"] = str(call.rate.limit)
        headers["x-ratelimit-remaining-requests"] = str(call.rate.remaining)
    return headers
