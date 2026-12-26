"""A fake OpenAI-compatible server in its own process, so the gateway's real HTTP adapter is used.

``/<name>/v1/chat/completions`` answers for the provider ``<name>``. ``POST /control`` changes the
pace of the answers and the faults of each provider while a test runs, and returns the number of
connections accepted so far.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import random
from dataclasses import dataclass, field
from typing import Any

import uvloop


@dataclass
class Settings:
    first_token_s: float = 0.05
    tokens: int = 50
    tokens_per_s: float = 500.0
    # By provider name: the share of calls refused with a 503, or 1.0 under "hang" for silence.
    fail: dict[str, float] = field(default_factory=dict)
    hang: dict[str, float] = field(default_factory=dict)


def fingerprint(question: str) -> str:
    """Starts every answer, so the load generator can tell whose question was answered."""
    return hashlib.sha256(question.encode()).hexdigest()[:16]


def _event(delta: dict[str, str], finish: str | None = None, usage: Any = None) -> bytes:
    choice = {"index": 0, "delta": delta, "finish_reason": finish}
    body = {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": "mock"}
    payload = body | {"choices": [choice]} | ({"usage": usage} if usage else {})
    return _chunk(b"data: " + json.dumps(payload, separators=(",", ":")).encode() + b"\n\n")


def _chunk(data: bytes) -> bytes:
    return b"%x\r\n%b\r\n" % (len(data), data)


def _response(status: str, body: bytes) -> bytes:
    head = f"HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {len(body)}"
    return head.encode() + b"\r\n\r\n" + body


_STREAM_HEAD = (
    b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\n\r\n"
)
_ROLE = _event({"role": "assistant"})
_WORD = "word "
_WORD_EVENT = _event({"content": _WORD})
_STREAM_END = _chunk(b"data: [DONE]\n\n") + b"0\r\n\r\n"


class Upstream:
    def __init__(self, seed: int) -> None:
        self._settings = Settings()
        self._rng = random.Random(seed)
        self._connections = 0

    async def serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self._connections += 1
        try:
            while True:
                head = (await reader.readuntil(b"\r\n\r\n")).decode("latin-1")
                path = head.split(" ", 2)[1]
                length = 0
                for line in head.split("\r\n")[1:]:
                    name, _, value = line.partition(":")
                    if name.lower() == "content-length":
                        length = int(value)
                body = await reader.readexactly(length)
                await self._respond(path, body, writer)
                await writer.drain()
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            writer.close()

    async def _respond(self, path: str, body: bytes, writer: asyncio.StreamWriter) -> None:
        arrived = asyncio.get_running_loop().time()
        if path == "/control":
            self._settings = Settings(**json.loads(body))
            writer.write(_response("200 OK", json.dumps(self._connections).encode()))
            return
        settings, provider = self._settings, path.split("/")[1]
        if self._rng.random() < settings.hang.get(provider, 0.0):
            await asyncio.sleep(3600)
        if self._rng.random() < settings.fail.get(provider, 0.0):
            # As fast as a real overload error: no thinking time.
            writer.write(_response("503 Service Unavailable", b'{"error":{"message":"injected"}}'))
            return
        await self._answer(json.loads(body), arrived, writer)

    async def _answer(
        self, request: dict[str, Any], arrived: float, writer: asyncio.StreamWriter
    ) -> None:
        settings = self._settings
        question = request["messages"][-1]["content"]
        prompt_chars = sum(len(message["content"]) for message in request["messages"])
        usage = {
            "prompt_tokens": prompt_chars // 4 + 1,
            "completion_tokens": settings.tokens,
        }
        # Every token is due at a fixed offset from the arrival, so timer errors do not add up.
        token_due = [
            arrived + settings.first_token_s + i / settings.tokens_per_s
            for i in range(settings.tokens)
        ]
        if not request.get("stream"):
            await _sleep_until(token_due[-1])
            text = fingerprint(question) + " " + _WORD * (settings.tokens - 1)
            message = {"role": "assistant", "content": text}
            choice = {"index": 0, "message": message, "finish_reason": "stop"}
            body = {"id": "x", "object": "chat.completion", "created": 0, "model": "mock"}
            payload = body | {"choices": [choice], "usage": usage}
            writer.write(_response("200 OK", json.dumps(payload, separators=(",", ":")).encode()))
            return
        writer.write(_STREAM_HEAD + _ROLE)
        for index, due in enumerate(token_due):
            await _sleep_until(due)
            if writer.is_closing():
                raise ConnectionResetError
            first = index == 0
            writer.write(_event({"content": fingerprint(question) + " "}) if first else _WORD_EVENT)
        writer.write(_event({}, "stop", usage) + _STREAM_END)


async def _sleep_until(due: float) -> None:
    delay = due - asyncio.get_running_loop().time()
    if delay > 0:
        await asyncio.sleep(delay)


async def _main(port: int, seed: int) -> None:
    server = await asyncio.start_server(Upstream(seed).serve, "127.0.0.1", port, backlog=2048)
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    uvloop.run(_main(args.port, args.seed))
