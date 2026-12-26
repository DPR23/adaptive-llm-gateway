"""Example configs are documentation that runs: they must load, and say what they claim to say."""

from __future__ import annotations

from pathlib import Path

import pytest

from llmgate.config import load_config
from llmgate.types import Tier

ROOT = Path(__file__).parents[2]
PRODUCTION = ROOT / "config" / "production.example.yaml"
ENVIRONMENT = {
    "FALLBACK_BASE_URL": "https://llm.example.com/v1",
    "FALLBACK_SMALL_MODEL": "small",
    "FALLBACK_SMALL_INPUT_USD_PER_MTOK": "0.25",
    "FALLBACK_SMALL_OUTPUT_USD_PER_MTOK": "1",
    "FALLBACK_LARGE_MODEL": "large",
    "FALLBACK_LARGE_INPUT_USD_PER_MTOK": "3",
    "FALLBACK_LARGE_OUTPUT_USD_PER_MTOK": "12.5",
    "EXAMPLE_TEAM_KEY_SHA256": "0" * 64,
    "LLMGATE_REDIS_URL": "redis://redis:6379/0",
    "LLMGATE_POSTGRES_DSN": "postgresql://postgres/llmgate",
}


def test_production_example(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in ENVIRONMENT.items():
        monkeypatch.setenv(name, value)
    cfg = load_config(PRODUCTION)

    for tier in Tier:
        providers = [cfg.models[alias].provider for alias in cfg.models_in(tier)]
        assert providers == ["anthropic", "fallback"], "each tier fails over to another company"
    # One million tokens in and one million out.
    assert cfg.models["claude-opus"].cost_nanousd(10**6, 10**6) == 24_000_000_000
    assert cfg.models["claude-haiku"].cost_nanousd(10**6, 10**6) == 600_000_000
    assert cfg.models["fallback-large"].output_usd_per_mtok == 12.5
    assert cfg.cache.backend == "postgres" and cfg.redis_url


@pytest.mark.parametrize("missing", ["FALLBACK_LARGE_INPUT_USD_PER_MTOK", "LLMGATE_REDIS_URL"])
def test_production_example_refuses_to_start_half_configured(
    missing: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name, value in ENVIRONMENT.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv(missing)
    with pytest.raises(ValueError, match=missing):
        load_config(PRODUCTION)


def test_local_example_needs_no_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("OLLAMA_BASE_URL", "LLMGATE_REDIS_URL", "LLMGATE_POSTGRES_DSN"):
        monkeypatch.delenv(name, raising=False)
    cfg = load_config(ROOT / "config" / "local-ollama.example.yaml")
    assert cfg.providers["ollama"].base_url == "http://127.0.0.1:11434/v1"
    assert cfg.redis_url is None and cfg.postgres_dsn is None


def test_compose_demo_needs_no_api_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLMGATE_REDIS_URL", "redis://redis:6379/0")
    monkeypatch.setenv("LLMGATE_POSTGRES_DSN", "postgresql://postgres/llmgate")
    cfg = load_config(ROOT / "deploy" / "gateway.demo.yaml")
    assert {provider.kind for provider in cfg.providers.values()} == {"mock"}
    assert all(provider.api_key_env is None for provider in cfg.providers.values())
