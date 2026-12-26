from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from llmgate.config import GatewayConfig, load_config
from llmgate.providers import (
    AnthropicProvider,
    MockProvider,
    OpenAICompatibleProvider,
    build_providers,
)

KEY = "sk-very-secret"


def config(**provider: Any) -> GatewayConfig:
    model = {"provider": "up", "upstream_model": "m"}
    prices = {"input_usd_per_mtok": 1, "output_usd_per_mtok": 1}
    return GatewayConfig.model_validate(
        {
            "providers": {"up": provider},
            "models": {
                "small": {**model, **prices, "tier": "weak"},
                "large": {**model, **prices, "tier": "strong"},
            },
            "tenants": {},
        }
    )


def openai_compatible(**extra: Any) -> GatewayConfig:
    return config(kind="openai_compatible", base_url="http://up.test/v1", **extra)


def test_demo_config_builds_named_mocks() -> None:
    demo = load_config(Path(__file__).parents[2] / "config" / "demo.yaml")
    providers = build_providers(demo)
    assert list(providers) == ["mock-a", "mock-b"]
    mock = providers["mock-a"]
    assert isinstance(mock, MockProvider)
    assert (mock.name, mock.options.latency_ms) == ("mock-a", 120)


async def test_http_providers_get_key_timeouts_and_options(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("anthropic")
    monkeypatch.setenv("UP_KEY", f"{KEY}\n")
    options = {"max_tokens_field": "max_completion_tokens"}
    openai = build_providers(
        openai_compatible(api_key_env="UP_KEY", read_timeout_s=7, options=options)
    )["up"]
    assert isinstance(openai, OpenAICompatibleProvider)
    assert openai._clients[0].headers["authorization"] == f"Bearer {KEY}"
    assert (openai._clients[0].timeout.connect, openai._clients[0].timeout.read) == (2.0, 7)
    assert openai._max_tokens_field == "max_completion_tokens"

    messages_api = build_providers(
        config(kind="anthropic", api_key_env="UP_KEY", read_timeout_s=7)
    )["up"]
    assert isinstance(messages_api, AnthropicProvider)
    assert messages_api._client.api_key == KEY
    assert messages_api._client.max_retries == 0
    await openai.aclose()
    await messages_api.aclose()


def test_a_local_server_needs_no_key() -> None:
    assert "up" in build_providers(openai_compatible())


@pytest.mark.parametrize("value", [None, "", "  \n"])
def test_missing_key_names_provider_and_variable(
    monkeypatch: pytest.MonkeyPatch, value: str | None
) -> None:
    monkeypatch.delenv("UP_KEY", raising=False)
    if value is not None:
        monkeypatch.setenv("UP_KEY", value)
    with pytest.raises(ValueError, match="provider 'up': environment variable UP_KEY is not set"):
        build_providers(openai_compatible(api_key_env="UP_KEY"))


@pytest.mark.parametrize("junk", ["\n", "\u2026"])
def test_a_key_that_cannot_be_a_header_is_refused_without_quoting_it(
    monkeypatch: pytest.MonkeyPatch, junk: str
) -> None:
    monkeypatch.setenv("UP_KEY", f"{KEY}{junk}tail")
    with pytest.raises(ValueError, match="UP_KEY holds characters") as info:
        build_providers(openai_compatible(api_key_env="UP_KEY"))
    assert KEY not in repr(info.value)


def test_a_key_pasted_where_the_variable_name_belongs_is_not_echoed() -> None:
    with pytest.raises(ValueError, match="must be the NAME") as info:
        build_providers(openai_compatible(api_key_env="gsk_abc123"))
    assert "gsk_abc123" not in repr(info.value)


@pytest.mark.parametrize("base_url", [None, "localhost:11434/v1"])
def test_openai_compatible_needs_an_http_base_url(base_url: str | None) -> None:
    with pytest.raises(ValueError, match="provider 'up': needs a base_url"):
        build_providers(config(kind="openai_compatible", base_url=base_url))


@pytest.mark.parametrize("kind", ["mock", "openai_compatible", "anthropic"])
def test_unknown_options_stop_the_start(kind: str) -> None:
    with pytest.raises(ValueError, match=r"(?s)provider 'up'.*latencyms"):
        build_providers(config(kind=kind, base_url="http://up.test", options={"latencyms": 1}))
