"""Open-loop load generator. Runs in its own process: a job comes in on stdin, results go to stdout.

Open loop means that requests leave on a schedule fixed in advance, whatever the server does. A
closed loop (N users who each wait for their answer) sends less when the server slows down, so it
never sees the queue it should measure. For the same reason latency counts from the time a request
was due, not from the time it was sent.
"""

from __future__ import annotations

import asyncio
import gc
import json
import re
import sys
import time
from dataclasses import dataclass
from typing import Any, cast

import httptools
import uvloop

# Timers are only good to about a millisecond. The last stretch before each send is spent polling,
# which costs a core but keeps the schedule.
_SPIN_S = 0.002
# The mock upstream starts every answer with a fingerprint of the question it was asked.
_FIRST_TOKEN = re.compile(rb'"content":"([0-9a-f]{16})')


@dataclass(slots=True)
class Result:
    """One request. Times are in seconds, from the moment the request was due."""

    due: float
    lag: float = 0.0
    first_token: float | None = None
    latency: float = 0.0
    status: int = 0  # 0: no response before the deadline
    ok: bool = False  # the whole answer arrived
    answer: str = ""  # fingerprint of the question that was answered
    cache: str = ""
    model: str = ""


class _Connection(asyncio.Protocol):
    """One keep-alive connection, carrying one request at a time."""

    def __init__(self) -> None:
        self._parser = httptools.HttpResponseParser(self)
        self._transport: asyncio.Transport | None = None
        self._done: asyncio.Future[None] | None = None

    def connection_made(self, transport: asyncio.BaseTransport) -> None:
        # uvloop's transports do not inherit from asyncio.Transport.
        self._transport = cast(asyncio.Transport, transport)

    @property
    def usable(self) -> bool:
        return self._transport is not None and not self._transport.is_closing()

    def close(self) -> None:
        if self._transport is not None:
            self._transport.abort()

    async def exchange(self, payload: bytes, result: Result) -> None:
        self._result = result
        self._body = bytearray()
        self._streamed = False
        self._done = asyncio.get_running_loop().create_future()
        assert self._transport is not None
        self._transport.write(payload)
        await self._done

    def data_received(self, data: bytes) -> None:
        self._parser.feed_data(data)

    def connection_lost(self, exc: Exception | None) -> None:
        self._transport = None
        if self._done is not None and not self._done.done():
            self._done.set_exception(ConnectionResetError())

    # Called by the parser:

    def on_header(self, name: bytes, value: bytes) -> None:
        match name.lower():
            case b"x-llmgate-cache":
                self._result.cache = value.decode()
            case b"x-llmgate-model":
                self._result.model = value.decode()
            case b"content-type":
                self._streamed = value.startswith(b"text/event-stream")

    def on_body(self, body: bytes) -> None:
        self._body += body
        if self._result.first_token is None and (match := _FIRST_TOKEN.search(self._body)):
            self._result.first_token = time.monotonic() - self._result.due
            self._result.answer = match[1].decode()

    def on_message_complete(self) -> None:
        result = self._result
        result.latency = time.monotonic() - result.due
        result.status = self._parser.get_status_code()
        # A stream that breaks after its 200 status line ends without [DONE].
        result.ok = result.status == 200 and (not self._streamed or b"[DONE]" in self._body)
        assert self._done is not None
        if not self._done.done():
            self._done.set_result(None)


class _Generator:
    def __init__(self, job: dict[str, Any]) -> None:
        self._job = job
        self._idle: list[_Connection] = []
        self._opened: list[_Connection] = []

    async def run(self) -> list[Result]:
        job = self._job
        self._idle = list(
            await asyncio.gather(*(self._connect() for _ in range(job["connections"])))
        )
        start = job["start"]
        tasks = []
        results = []
        for offset, body in job["requests"]:
            due = start + offset
            payload = _http_request(job, body)
            while (wait := due - time.monotonic()) > 0:  # noqa: ASYNC110 - waits for a time
                await asyncio.sleep(wait - _SPIN_S if wait > _SPIN_S else 0)
            result = Result(due)
            results.append(result)
            tasks.append(asyncio.create_task(self._send(payload, result)))
            # Lets the request leave before the next one is prepared.
            await asyncio.sleep(0)
        if tasks:
            _, late = await asyncio.wait(tasks, timeout=job["drain_s"])
            for task in late:
                task.cancel()
        now = time.monotonic()
        for result in results:
            if not result.latency:
                # Not answered in time. Its true latency is longer than this.
                result.latency = now - result.due
        for connection in self._opened:
            connection.close()
        return results

    async def _send(self, payload: bytes, result: Result) -> None:
        # Taken before a connection is opened: a server too busy to accept one is not our lag.
        result.lag = time.monotonic() - result.due
        connection = None
        while self._idle and not (connection := self._idle.pop()).usable:
            connection = None
        try:
            if connection is None:
                connection = await self._connect()
            await connection.exchange(payload, result)
        except OSError:
            result.latency = time.monotonic() - result.due
            return
        self._idle.append(connection)

    async def _connect(self) -> _Connection:
        loop = asyncio.get_running_loop()
        _, connection = await loop.create_connection(
            _Connection, self._job["host"], self._job["port"]
        )
        self._opened.append(connection)
        return connection


def _http_request(job: dict[str, Any], body: str) -> bytes:
    raw = body.encode()
    head = (
        f"POST {job['path']} HTTP/1.1\r\nhost: bench\r\nauthorization: {job['authorization']}\r\n"
        f"content-type: application/json\r\ncontent-length: {len(raw)}\r\n\r\n"
    )
    return head.encode() + raw


def main() -> None:
    job = json.load(sys.stdin)
    # A collection pause would look like latency. The process lives for one run, so memory is fine.
    gc.collect()
    gc.disable()
    results = uvloop.run(_Generator(job).run())
    columns = {name: [getattr(result, name) for result in results] for name in Result.__slots__}
    json.dump(columns, sys.stdout)


if __name__ == "__main__":
    main()
