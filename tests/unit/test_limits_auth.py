import hashlib
import hmac
import subprocess
import sys

import pytest

from llmgate.config import GatewayConfig
from llmgate.errors import AuthenticationFailed
from llmgate.limits.auth import Authenticator, generate_api_key


def config(keys: dict[str, str]) -> GatewayConfig:
    price = {"input_usd_per_mtok": 1, "output_usd_per_mtok": 1}
    return GatewayConfig.model_validate(
        {
            "providers": {"p": {"kind": "mock"}},
            "models": {
                "w": {"provider": "p", "upstream_model": "w", "tier": "weak", **price},
                "s": {"provider": "p", "upstream_model": "s", "tier": "strong", **price},
            },
            "tenants": {
                name: {"api_key_sha256": hashlib.sha256(key.encode()).hexdigest()}
                for name, key in keys.items()
            },
        }
    )


@pytest.fixture
def auth() -> Authenticator:
    return Authenticator(config({"first": "key-1", "second": "key-2", "third": "key-3"}))


@pytest.mark.parametrize("name, key", [("first", "key-1"), ("second", "key-2"), ("third", "key-3")])
def test_each_key_maps_to_its_own_tenant(auth: Authenticator, name: str, key: str) -> None:
    tenant, settings = auth.authenticate(f"Bearer {key}")
    assert tenant == name
    assert settings.api_key_sha256 == hashlib.sha256(key.encode()).hexdigest()


def test_scheme_is_case_insensitive(auth: Authenticator) -> None:
    assert auth.authenticate("bearer key-1")[0] == "first"


@pytest.mark.parametrize(
    "header",
    [None, "", "Bearer", "Bearer ", "key-1", "Basic key-1", "Bearer key-9", "Bearer key-1 key-2"],
)
def test_anything_else_is_rejected(auth: Authenticator, header: str | None) -> None:
    with pytest.raises(AuthenticationFailed) as error:
        auth.authenticate(header)
    assert error.value.http_status == 401


def test_the_stored_hash_is_not_itself_a_credential(auth: Authenticator) -> None:
    stored = hashlib.sha256(b"key-1").hexdigest()
    with pytest.raises(AuthenticationFailed):
        auth.authenticate(f"Bearer {stored}")


@pytest.mark.parametrize("key", ["key-1", "key-3", "unknown"])
def test_every_tenant_is_compared_whoever_matches(
    auth: Authenticator, monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    compared: list[str] = []

    def spy(known: str, given: str) -> bool:
        compared.append(known)
        return known == given

    monkeypatch.setattr(hmac, "compare_digest", spy)
    if key == "unknown":
        with pytest.raises(AuthenticationFailed):
            auth.authenticate(f"Bearer {key}")
    else:
        auth.authenticate(f"Bearer {key}")
    assert len(compared) == 3


def test_tenants_sharing_a_key_are_a_configuration_error() -> None:
    with pytest.raises(ValueError, match="same api_key_sha256"):
        Authenticator(config({"a": "same", "b": "same"}))


def test_generated_keys_are_unique_and_authenticate() -> None:
    key, digest = generate_api_key()
    assert key != generate_api_key()[0]
    assert digest == hashlib.sha256(key.encode()).hexdigest()
    assert Authenticator(config({"a": key})).authenticate(f"Bearer {key}")[0] == "a"


def test_command_line_prints_a_key_and_its_hash_without_warnings() -> None:
    run = subprocess.run(
        [sys.executable, "-W", "error", "-m", "llmgate.limits.auth"],
        capture_output=True,
        text=True,
        check=True,
    )
    key, digest = (line.split()[-1] for line in run.stdout.splitlines())
    assert digest == hashlib.sha256(key.encode()).hexdigest()
    assert run.stderr == ""
