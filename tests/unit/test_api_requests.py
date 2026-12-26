"""Which OpenAI request shapes are accepted, and which are refused rather than ignored."""

import json
from typing import Any

import pytest

from llmgate.api.wire import parse_chat_request
from llmgate.errors import InvalidRequest
from llmgate.types import ChatRequest


def parse(**fields: Any) -> ChatRequest:
    body = {"messages": [{"role": "user", "content": "hi"}], **fields}
    return parse_chat_request(json.dumps(body).encode())


@pytest.mark.parametrize(
    "field",
    [
        {"tools": [{"type": "function", "function": {"name": "f"}}]},
        {"response_format": {"type": "json_object"}},
        {"stop": ["\n"]},
        {"n": 2},
    ],
)
def test_parameters_that_would_change_the_answer_are_refused(field: dict[str, Any]) -> None:
    with pytest.raises(InvalidRequest, match=f"not supported by this gateway: {next(iter(field))}"):
        parse(**field)


def test_unused_and_harmless_parameters_are_accepted() -> None:
    request = parse(tools=None, stop=[], n=1, logprobs=False, user="u-1", seed=7)
    assert request == parse()


def test_both_names_of_the_token_limit_work() -> None:
    assert parse(max_completion_tokens=50).max_tokens == 50
    assert parse(max_tokens=20, max_completion_tokens=50).max_tokens == 20


def test_text_parts_are_joined_and_other_parts_refused() -> None:
    parts = [{"type": "text", "text": "Hello, "}, {"type": "text", "text": "world"}]
    assert parse(messages=[{"role": "user", "content": parts}]).last_user_text == "Hello, world"
    image = [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]
    with pytest.raises(InvalidRequest, match="only text content is supported"):
        parse(messages=[{"role": "user", "content": image}])
