from __future__ import annotations

from typing import Any

import pytest

from llmgate.cache.keys import cache_key, exact_key
from llmgate.interfaces import CacheKey
from llmgate.types import ChatRequest, Message


def key(text: str = "hi", *, tenant: str = "acme", version: str = "v1", **fields: Any) -> CacheKey:
    history = fields.pop("history", [])
    request = ChatRequest(messages=[*history, Message(role="user", content=text)], **fields)
    found = cache_key(tenant, request, version)
    assert found is not None
    return found


def test_same_request_has_the_same_key() -> None:
    assert key() == key()


def test_streaming_does_not_change_the_key() -> None:
    assert key(stream=True) == key(stream=False)


def test_the_last_user_message_does_not_change_the_partition() -> None:
    assert key("one").partition == key("two").partition
    assert key("one").exact != key("two").exact


@pytest.mark.parametrize(
    "other",
    [
        {"tenant": "globex"},
        {"version": "v2"},
        {"model": "strong"},
        {"max_tokens": 10},
        {"temperature": 0.0},
        {"history": [Message(role="system", content="Be brief.")]},
        {"history": [Message(role="user", content="a"), Message(role="assistant", content="b")]},
    ],
)
def test_everything_else_changes_the_partition(other: dict[str, Any]) -> None:
    assert key(**other).partition != key().partition
    assert key(**other).exact != key().exact


@pytest.mark.parametrize(
    ("first", "second"),
    [
        # Text moves across the boundary between two messages.
        (
            [Message(role="user", content="ab"), Message(role="assistant", content="c")],
            [Message(role="user", content="a"), Message(role="assistant", content="bc")],
        ),
        # The same words under another role.
        ([Message(role="system", content="x")], [Message(role="assistant", content="x")]),
        # One message that spells out the encoding of two.
        (
            [Message(role="user", content="a"), Message(role="user", content="b")],
            [Message(role="user", content='a"],["user","b')],
        ),
    ],
)
def test_no_boundary_can_move(first: list[Message], second: list[Message]) -> None:
    assert key(history=first).partition != key(history=second).partition


def test_tenant_and_model_cannot_trade_characters() -> None:
    assert key(tenant="ab", model="c").partition != key(tenant="a", model="bc").partition


def test_text_cannot_leak_into_the_partition() -> None:
    assert exact_key("ab", "c") != exact_key("a", "bc")


@pytest.mark.parametrize("text", ["hi\n", "\nhi", "hi  ", "\r\nhi\r\n"])
def test_surrounding_blank_space_is_ignored(text: str) -> None:
    assert key(text) == key("hi")


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("if x:\n    y()\nz()", "if x:\n    y()\n    z()"),
        ("    return x\nreturn y", "return x\nreturn y"),
        ("US", "us"),
        ("a b", "a  b"),
        ("what is a 'x '", "what is a 'x'"),
    ],
)
def test_differences_that_can_matter_are_kept(first: str, second: str) -> None:
    assert key(first).exact != key(second).exact


def test_any_text_can_be_hashed() -> None:
    # A lone surrogate cannot be encoded as UTF-8; the key must not raise on it.
    broken = Message.model_construct(role="user", content="\ud800")
    request = ChatRequest.model_construct(messages=[broken])
    assert cache_key("acme", request, "v1") is not None


@pytest.mark.parametrize(
    ("fields", "cacheable"),
    [
        ({}, True),
        ({"temperature": 0.0}, True),
        ({"temperature": 0.1}, False),
        ({"cache": False}, False),
    ],
)
def test_when_a_request_may_be_cached(fields: dict[str, Any], cacheable: bool) -> None:
    request = ChatRequest(messages=[Message(role="user", content="hi")], **fields)
    assert (cache_key("acme", request, "v1") is not None) is cacheable


def test_a_request_that_does_not_end_with_the_user_is_not_cached() -> None:
    messages = [Message(role="user", content="hi"), Message(role="assistant", content="Sure,")]
    assert cache_key("acme", ChatRequest(messages=messages), "v1") is None
