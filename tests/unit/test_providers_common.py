from __future__ import annotations

import time

import pytest

from llmgate import errors
from llmgate.providers._common import (
    error_class,
    parse_retry_after,
    rejection_detail,
)
from llmgate.providers._sse import SSEDecoder
from llmgate.tokens import estimate_usage
from llmgate.types import Message, Usage


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (307, errors.ProviderError),
        (400, errors.ProviderRejected),
        (401, errors.ProviderAuthFailed),
        (402, errors.ProviderError),
        (403, errors.ProviderAuthFailed),
        (404, errors.ProviderError),
        (408, errors.ProviderTimeout),
        (409, errors.ProviderUnavailable),
        (413, errors.ProviderRejected),
        (422, errors.ProviderRejected),
        (425, errors.ProviderUnavailable),
        (429, errors.ProviderRateLimited),
        (500, errors.ProviderUnavailable),
        (503, errors.ProviderUnavailable),
        (504, errors.ProviderTimeout),
        (529, errors.ProviderUnavailable),
    ],
)
def test_status_decides_the_error_class(status: int, expected: type[errors.ProviderError]) -> None:
    assert error_class(status) is expected


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        (None, None),
        ("7", 7.0),
        ("0.5", 0.5),
        ("-3", 0.0),
        # 1_000_000_000 is Sun, 09 Sep 2001 01:46:40 GMT.
        ("Sun, 09 Sep 2001 01:47:10 GMT", 30.0),
        ("Sun, 09 Sep 2001 01:46:00 GMT", 0.0),
        ("soon", None),
        ("nan", None),
        ("inf", None),
    ],
)
def test_retry_after_forms(header: str | None, expected: float | None) -> None:
    assert parse_retry_after(header, now=1_000_000_000) == expected


def test_retry_after_date_without_a_zone_is_utc(monkeypatch: pytest.MonkeyPatch) -> None:
    # RFC 9110 still requires accepting the old asctime form, which names no zone.
    monkeypatch.setenv("TZ", "Asia/Kolkata")
    time.tzset()
    try:
        assert parse_retry_after("Sun Sep  9 01:47:10 2001", now=1_000_000_000) == 30.0
    finally:
        monkeypatch.undo()
        time.tzset()


def test_retry_after_date_is_relative_to_the_current_time_by_default() -> None:
    assert parse_retry_after("Sun, 09 Sep 2001 01:47:10 GMT") == 0.0


def test_rejection_detail_is_redacted_and_bounded() -> None:
    assert rejection_detail("key sk-1 is bad", "sk-1") == "key [redacted] is bad"
    assert len(rejection_detail("x" * 5000, None)) == 300


def test_usage_estimate_rounds_up_and_counts_every_message() -> None:
    messages = [Message(role="system", content="abcd"), Message(role="user", content="e")]
    assert estimate_usage(messages, 9) == Usage(prompt_tokens=2, completion_tokens=3)


SSE_CASES = {
    "one event": (b"data: a\n\n", ["a"]),
    "no space after the colon": (b"data:a\n\n", ["a"]),
    "only one space is stripped": (b"data:  a\n\n", [" a"]),
    "comments": (b": ping\n\n:\ndata: a\n: ping\n\n", ["a"]),
    "multi-line data": (b"data: a\ndata: b\n\n", ["a\nb"]),
    "other fields": (b"event: x\nid: 1\nretry: 5\ndata: a\n\n", ["a"]),
    "crlf": (b"data: a\r\n\r\ndata: b\r\n\r\n", ["a", "b"]),
    "crlf inside one event": (b"data: a\r\ndata: b\r\n\r\n", ["a\nb"]),
    "bare cr": (b"data: a\r\rdata: b\r\r", ["a", "b"]),
    "multi-byte text": ("data: h\u00e9 \U0001f600\n\n".encode(), ["h\u00e9 \U0001f600"]),
    "unicode line separators are text": ("data: a\u2028b\x85c\n\n".encode(), ["a\u2028b\x85c"]),
    "unfinished event is not delivered": (b"data: a\n\ndata: b\n", ["a"]),
}


@pytest.mark.parametrize(("raw", "expected"), SSE_CASES.values(), ids=SSE_CASES.keys())
@pytest.mark.parametrize("size", [1, 2, 3, 1000])
def test_sse_does_not_depend_on_where_the_bytes_are_cut(
    raw: bytes, expected: list[str], size: int
) -> None:
    decoder = SSEDecoder()
    events: list[str] = []
    for start in range(0, len(raw), size):
        events += decoder.feed(raw[start : start + size])
        events += decoder.feed(b"")
    assert events == expected
