"""Typed configuration, loaded from YAML. ``${VAR}`` and ``${VAR:-default}`` read the environment.

Secrets never belong in the YAML itself: providers name the environment variable that holds them.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from llmgate.types import Tier

_ENV = re.compile(r"\$\{([A-Z0-9_]+)(?::-([^}]*))?\}")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ProviderConfig(_Strict):
    kind: Literal["mock", "openai_compatible", "anthropic"]
    base_url: str | None = None
    api_key_env: str | None = None
    connect_timeout_s: float = 2.0
    # Longest silence tolerated between bytes, not a cap on the whole answer.
    read_timeout_s: float = 30.0
    # Adapter-specific settings, e.g. the mock provider's latency and failure rate.
    options: dict[str, Any] = Field(default_factory=dict)


class ModelConfig(_Strict):
    provider: str
    upstream_model: str
    tier: Tier
    # US dollars per million tokens, the unit vendors publish.
    input_usd_per_mtok: float = Field(ge=0)
    output_usd_per_mtok: float = Field(ge=0)
    default_max_tokens: int = 1024

    def cost_nanousd(self, prompt_tokens: int, completion_tokens: int) -> int:
        """Integer nano-dollars, so summing millions of requests cannot drift."""
        return prompt_tokens * round(self.input_usd_per_mtok * 1000) + completion_tokens * round(
            self.output_usd_per_mtok * 1000
        )


class ResilienceConfig(_Strict):
    # Attempts per model, including the first.
    max_attempts: int = Field(default=2, ge=1)
    backoff_base_s: float = 0.1
    backoff_cap_s: float = 2.0
    # Budget for the whole request across every retry and failover; streams: until first token.
    deadline_s: float = 60.0
    # Opens when this share of the last breaker_window calls to start has failed. Smaller windows
    # trip by chance: at 20 calls, a model failing 20% of the time trips within seconds under load.
    breaker_window: int = Field(default=50, ge=1)
    breaker_min_calls: int = Field(default=10, ge=1)
    breaker_failure_ratio: float = 0.5
    breaker_open_s: float = 10.0


class CacheConfig(_Strict):
    enabled: bool = True
    backend: Literal["memory", "postgres"] = "memory"
    semantic: bool = True
    similarity_threshold: float = Field(default=0.92, ge=0, le=1)
    guards: bool = True
    ttl_s: float = 3600.0
    max_entries: int = 10_000


class RoutingConfig(_Strict):
    policy: Literal["learned", "always_strong", "always_weak", "random"] = "learned"
    artifact: str = "artifacts/router"
    # Send to the strong tier when score >= threshold. None uses the artifact's own default.
    threshold: float | None = Field(default=None, ge=0, le=1)
    random_strong_fraction: float = Field(default=0.5, ge=0, le=1)
    # Share of traffic held out to always_strong, to keep measuring the router. 0 disables it.
    holdout_fraction: float = Field(default=0.0, ge=0, le=1)
    seed: str = "llmgate"


class TenantConfig(_Strict):
    # SHA-256 hex digest of the API key. The key itself is never stored.
    api_key_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    requests_per_minute: int = Field(default=60, ge=1)
    burst: int = Field(default=20, ge=1)
    daily_budget_usd: float | None = None


class GatewayConfig(_Strict):
    providers: dict[str, ProviderConfig]
    # Order matters: within a tier, earlier models are tried first.
    models: dict[str, ModelConfig]
    tenants: dict[str, TenantConfig]
    resilience: ResilienceConfig = ResilienceConfig()
    cache: CacheConfig = CacheConfig()
    routing: RoutingConfig = RoutingConfig()
    # Unset means in-process state, which is only correct for a single replica.
    redis_url: str | None = None
    postgres_dsn: str | None = None
    embedder: Literal["minilm", "hash"] = "minilm"
    request_log: bool = True
    # A page at / to try the gateway in a browser. It uses the public demo key, so leave it off
    # wherever real models are configured.
    demo_page: bool = False

    @model_validator(mode="after")
    def _check_references(self) -> Self:
        for alias, model in self.models.items():
            if model.provider not in self.providers:
                raise ValueError(f"model {alias!r} uses unknown provider {model.provider!r}")
            if alias in {"auto", *Tier}:
                raise ValueError(f"model alias {alias!r} is reserved")
        for tier in Tier:
            if not self.models_in(tier):
                raise ValueError(f"no model configured for tier {tier.value!r}")
        if self.cache.backend == "postgres" and not self.postgres_dsn:
            raise ValueError("cache.backend 'postgres' needs postgres_dsn")
        return self

    def models_in(self, tier: Tier) -> list[str]:
        return [alias for alias, model in self.models.items() if model.tier == tier]


def _expand(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand(v) for v in value]
    if not isinstance(value, str):
        return value

    def substitute(match: re.Match[str]) -> str:
        name, default = match.group(1), match.group(2)
        found = os.environ.get(name, default)
        if found is None:
            raise ValueError(f"environment variable {name} is not set")
        return found

    expanded = _ENV.sub(substitute, value)
    # "${REDIS_URL:-}" means "optional": treat an empty expansion as unset.
    return None if expanded == "" and value != "" else expanded


def load_config(path: str | Path) -> GatewayConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return GatewayConfig.model_validate(_expand(raw))
