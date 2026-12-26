from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from llmgate.config import GatewayConfig, ModelConfig, load_config
from llmgate.types import Tier

DEMO = Path(__file__).parents[2] / "config" / "demo.yaml"


def raw_config(**changes: Any) -> dict[str, Any]:
    model = {"provider": "p", "input_usd_per_mtok": 1, "output_usd_per_mtok": 2}
    return {
        "providers": {"p": {"kind": "mock"}},
        "models": {
            "small": {**model, "upstream_model": "s", "tier": "weak"},
            "large": {**model, "upstream_model": "l", "tier": "strong"},
        },
        "tenants": {"t": {"api_key_sha256": "0" * 64}},
        **changes,
    }


def test_the_demo_config_needs_no_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLMGATE_REDIS_URL", raising=False)
    monkeypatch.delenv("LLMGATE_POSTGRES_DSN", raising=False)
    cfg = load_config(DEMO)
    assert cfg.redis_url is None
    assert cfg.postgres_dsn is None
    assert cfg.models_in(Tier.WEAK) == ["small-1", "small-2"]


def test_environment_variables_are_expanded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("LLMGATE_REDIS_URL", "redis://cache:6379/0")
    assert load_config(DEMO).redis_url == "redis://cache:6379/0"

    path = tmp_path / "c.yaml"
    path.write_text("redis_url: ${LLMGATE_UNSET_VARIABLE}")
    with pytest.raises(ValueError, match="LLMGATE_UNSET_VARIABLE is not set"):
        load_config(path)


def test_costs_are_exact_integers() -> None:
    model = ModelConfig(
        provider="p",
        upstream_model="m",
        tier=Tier.WEAK,
        input_usd_per_mtok=0.1,
        output_usd_per_mtok=0.5,
    )
    # 0.1 + 0.2 style float error would show up here: a million tokens is exactly 0.10 dollars.
    assert model.cost_nanousd(1_000_000, 0) == 100_000_000
    assert model.cost_nanousd(3, 7) == 3 * 100 + 7 * 500


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"providers": {"other": {"kind": "mock"}}}, "unknown provider"),
        ({"cache": {"backend": "postgres"}}, "needs postgres_dsn"),
        ({"routing": {"random_strong_fraction": 1.5}}, "less than or equal to 1"),
        ({"routing": {"treshold": 0.5}}, "Extra inputs are not permitted"),
        ({"tenants": {"t": {"api_key_sha256": "my-plain-key"}}}, "should match pattern"),
    ],
)
def test_mistakes_stop_startup(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        GatewayConfig.model_validate(raw_config(**changes))


def test_every_tier_needs_a_model_and_aliases_must_not_shadow_tiers() -> None:
    raw = raw_config()
    del raw["models"]["large"]
    with pytest.raises(ValidationError, match="no model configured for tier 'strong'"):
        GatewayConfig.model_validate(raw)

    raw = raw_config()
    raw["models"]["auto"] = raw["models"]["small"]
    with pytest.raises(ValidationError, match="reserved"):
        GatewayConfig.model_validate(raw)
