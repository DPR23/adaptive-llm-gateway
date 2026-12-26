"""Incremental parser for server-sent events."""

from __future__ import annotations

import re
from collections.abc import AsyncIterable, AsyncIterator

# Only these three end a line in SSE. str.splitlines (and so httpx's aiter_lines) also splits on
# U+2028 and friends, which may appear unescaped inside a JSON string and would cut it in two.
_LINE_END = re.compile(rb"\r\n|\r|\n")


class SSEDecoder:
    """Does no I/O, so tests can cut the bytes anywhere."""

    def __init__(self) -> None:
        self._partial = b""
        self._data: list[str] = []
        self._ended_with_cr = False

    def feed(self, chunk: bytes) -> list[str]:
        """The data of every event completed by this chunk. An unfinished event stays buffered."""
        if self._ended_with_cr and chunk.startswith(b"\n"):
            chunk = chunk[1:]
        elif not chunk:
            return []
        self._ended_with_cr = chunk.endswith(b"\r")
        # Lines are decoded whole, so a multi-byte character split across chunks is safe.
        *lines, self._partial = _LINE_END.split(self._partial + chunk)
        events = []
        for line in lines:
            if not line:
                if self._data:
                    events.append("\n".join(self._data))
                    self._data = []
                continue
            # A comment (": keep-alive") has an empty field name and is skipped with the others.
            field, _, value = line.partition(b":")
            if field == b"data":
                self._data.append(value.removeprefix(b" ").decode("utf-8", "replace"))
        return events


async def iter_events(chunks: AsyncIterable[bytes]) -> AsyncIterator[str]:
    decoder = SSEDecoder()
    async for chunk in chunks:
        for event in decoder.feed(chunk):
            yield event
