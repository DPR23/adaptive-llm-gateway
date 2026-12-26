"""Token counts for when no upstream has reported any."""

from __future__ import annotations

import math
from collections.abc import Iterable

from llmgate.types import Message, Usage

_CHARS_PER_TOKEN = 4


def estimate_usage(messages: Iterable[Message], completion_chars: int) -> Usage:
    """Roughly four characters per token: right for English prose, too low for code and CJK."""
    prompt_chars = sum(len(message.content) for message in messages)
    return Usage(
        prompt_tokens=math.ceil(prompt_chars / _CHARS_PER_TOKEN),
        completion_tokens=math.ceil(completion_chars / _CHARS_PER_TOKEN),
    )
