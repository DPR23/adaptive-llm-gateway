"""Builds the configured providers. Anything wrong with them stops the gateway from starting."""

from __future__ import annotations

import os
import re

from llmgate.config import GatewayConfig, ProviderConfig
from llmgate.interfaces import Provider
from llmgate.providers.anthropic import AnthropicProvider
from llmgate.providers.mock import MockProvider
from llmgate.providers.openai_compatible import OpenAICompatibleProvider


def build_providers(cfg: GatewayConfig) -> dict[str, Provider]:
    providers: dict[str, Provider] = {}
    for name, provider in cfg.providers.items():
        try:
            providers[name] = _build(name, provider)
        except (ImportError, TypeError, ValueError) as exc:  # TypeError: an unknown option
            raise ValueError(f"provider {name!r}: {exc}") from exc
    return providers


def _build(name: str, cfg: ProviderConfig) -> Provider:
    api_key = _api_key(cfg.api_key_env)
    match cfg.kind:
        case "mock":
            return MockProvider(name, **cfg.options)
        case "openai_compatible":
            if cfg.base_url is None or not cfg.base_url.startswith(("http://", "https://")):
                raise ValueError("needs a base_url that starts with http:// or https://")
            return OpenAICompatibleProvider(
                name,
                base_url=cfg.base_url,
                api_key=api_key,
                connect_timeout_s=cfg.connect_timeout_s,
                read_timeout_s=cfg.read_timeout_s,
                **cfg.options,
            )
        case "anthropic":
            return AnthropicProvider(
                name,
                api_key=api_key,
                base_url=cfg.base_url,
                connect_timeout_s=cfg.connect_timeout_s,
                read_timeout_s=cfg.read_timeout_s,
                **cfg.options,
            )


def _api_key(variable: str | None) -> str | None:
    if variable is None:
        return None
    if not re.fullmatch(r"[A-Z0-9_]+", variable):
        # Not echoed: the usual mistake is to paste the key itself here.
        raise ValueError("api_key_env must be the NAME of an environment variable, in capitals")
    # Keys mounted from files often end in a newline.
    key = os.environ.get(variable, "").strip()
    if not key:
        raise ValueError(f"environment variable {variable} is not set")
    if not (key.isascii() and key.isprintable()):
        # An HTTP library would reject it later, with an error that quotes the whole header.
        raise ValueError(f"environment variable {variable} holds characters no API key can have")
    return key
