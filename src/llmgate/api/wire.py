"""OpenAI's wire format: request parsing, response bodies, SSE events and the error envelope."""

from __future__ import annotations

import json
import logging
import math
import traceback
from collections.abc import AsyncIterator, Mapping
from typing import Any

from fastapi.responses import JSONResponse
from pydantic import ValidationError

from llmgate.errors import AuthenticationFailed, GatewayError, InvalidRequest, RateLimitExceeded
from llmgate.pipeline import AnswerStream
from llmgate.types import ChatRequest, Completion, RequestRecord, Usage

logger = logging.getLogger(__name__)


def parse_chat_request(body: bytes) -> ChatRequest:
    try:
        return ChatRequest.model_validate_json(body)
    except ValidationError as error:
        first = error.errors(include_url=False, include_context=False, include_input=False)[0]
        where = ".".join(str(part) for part in first["loc"])
        # Not chained: the validation error quotes the body, which holds the prompt.
        raise InvalidRequest(f"{where}: {first['msg']}" if where else first["msg"]) from None


def completion_body(record: RequestRecord, completion: Completion) -> dict[str, Any]:
    return {
        "id": f"chatcmpl-{record.request_id}",
        "object": "chat.completion",
        "created": int(record.created_at),
        "model": record.model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": completion.text},
                "finish_reason": completion.finish_reason,
            }
        ],
        "usage": _usage_body(completion.usage),
    }


async def sse_events(answer: AnswerStream, record: RequestRecord) -> AsyncIterator[str]:
    """The answer as server-sent events."""
    # Usage rides on the last chunk. OpenAI sends it in an extra chunk with no choices, but only on
    # request: a client that did not ask may index ``choices[0]`` in every chunk and crash.
    head = {
        "id": f"chatcmpl-{record.request_id}",
        "object": "chat.completion.chunk",
        "created": int(record.created_at),
        "model": record.model,
    }
    delta: dict[str, str] = {"role": "assistant"}
    try:
        async for chunk in answer:
            if chunk.delta:
                delta["content"] = chunk.delta
            choice = {"index": 0, "delta": delta, "finish_reason": chunk.finish_reason}
            usage = {"usage": _usage_body(chunk.usage)} if chunk.usage else {}
            yield _event(head | {"choices": [choice]} | usage)
            delta = {}
        yield "data: [DONE]\n\n"
    except Exception as error:
        # The 200 status line is long gone, so the failure has to travel inside the stream. No
        # [DONE] follows it: that would tell the client that the answer is whole.
        yield _event(error_body(error))


def error_response(error: Exception, headers: Mapping[str, str] | None = None) -> JSONResponse:
    status = error.http_status if isinstance(error, GatewayError) else GatewayError.http_status
    extra = dict(headers or {})
    if isinstance(error, AuthenticationFailed):
        extra["www-authenticate"] = "Bearer"
    if isinstance(error, GatewayError) and error.retry_after is not None:
        # Rounded up: a client that comes back a fraction too early is only turned away again.
        extra["retry-after"] = str(max(1, math.ceil(error.retry_after)))
    return JSONResponse(error_body(error), status, extra)


def error_body(error: Exception) -> dict[str, Any]:
    if not isinstance(error, GatewayError):
        # The stack says where it broke. The exception's message stays out of the log as well as
        # out of the response, because it may quote the prompt.
        stack = "".join(traceback.format_tb(error.__traceback__))
        logger.error("unhandled %s\n%s", type(error).__name__, stack)
        error = GatewayError("internal error")
    if isinstance(error, RateLimitExceeded):
        kind = "rate_limit_error"
    else:
        kind = "server_error" if error.http_status >= 500 else "invalid_request_error"
    return {"error": {"message": error.message, "type": kind, "param": None, "code": error.code}}


def _usage_body(usage: Usage) -> dict[str, int]:
    return {
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.total_tokens,
    }


def _event(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, separators=(',', ':'))}\n\n"
