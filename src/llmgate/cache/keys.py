"""Cache keys: which requests may share an answer.

Everything that can change an answer, except the last user message, goes into the partition. Only
requests in the same partition are ever compared, so a question from another tenant or under another
system prompt cannot match, however similar it is.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from llmgate.interfaces import CacheKey
from llmgate.types import ChatRequest


def cache_key(tenant: str, request: ChatRequest, embedder_version: str) -> CacheKey | None:
    """None when the request must not be cached."""
    *history, last = request.messages
    # An explicit temperature above 0 asks for variety, which a cache would take away.
    if not request.cache or last.role != "user" or (request.temperature or 0) > 0:
        return None
    partition = _digest(
        [
            tenant,
            request.model,
            [[message.role, message.content] for message in history],
            request.max_tokens,
            request.temperature,
            embedder_version,
        ]
    )
    text = _normalise(last.content)
    return CacheKey(partition=partition, text=text, exact=exact_key(partition, text))


def exact_key(partition: str, text: str) -> str:
    return _digest([partition, text])


def _digest(fields: list[Any]) -> str:
    # JSON quotes and escapes every string, so ["ab", "c"] and ["a", "bc"] stay different. Joining
    # the fields with a separator would not guarantee that: a prompt can contain any separator.
    return hashlib.sha256(json.dumps(fields).encode("ascii")).hexdigest()


def _normalise(text: str) -> str:
    # Spaces inside the text, and the first line's indentation, carry meaning in pasted code.
    return text.replace("\r\n", "\n").lstrip("\n").rstrip()
