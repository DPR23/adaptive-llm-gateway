"""API key authentication. Only SHA-256 digests of keys are ever stored."""

from __future__ import annotations

import hashlib
import hmac
import secrets

from llmgate.config import GatewayConfig, TenantConfig
from llmgate.errors import AuthenticationFailed


def _sha256(key: str) -> str:
    # A fast hash is safe here because keys are 256 random bits: nobody can enumerate them, however
    # cheap each guess is. Passwords are guessable, so they need a slow salted hash such as Argon2.
    return hashlib.sha256(key.encode()).hexdigest()


def generate_api_key() -> tuple[str, str]:
    """A new random key and the digest to put in ``api_key_sha256``."""
    # The fixed prefix lets secret scanners recognise a leaked key.
    key = f"llmg_{secrets.token_urlsafe(32)}"
    return key, _sha256(key)


class Authenticator:
    def __init__(self, cfg: GatewayConfig) -> None:
        self._tenants = [
            (tenant.api_key_sha256, name, tenant) for name, tenant in cfg.tenants.items()
        ]
        if len({digest for digest, _, _ in self._tenants}) != len(self._tenants):
            raise ValueError("two tenants have the same api_key_sha256")

    def authenticate(self, authorization_header: str | None) -> tuple[str, TenantConfig]:
        """The tenant name and settings for a ``Bearer <key>`` header."""
        scheme, _, key = (authorization_header or "").partition(" ")
        key = key.strip()
        if scheme.lower() != "bearer" or not key:
            raise AuthenticationFailed("expected an 'Authorization: Bearer <key>' header")

        digest = _sha256(key)
        match: tuple[str, TenantConfig] | None = None
        # Every tenant is compared, with no early exit, so the response time says nothing about
        # which tenant matched or how many characters of a digest were right.
        for known, name, tenant in self._tenants:
            if hmac.compare_digest(known, digest):
                match = (name, tenant)
        if match is None:
            raise AuthenticationFailed("unknown API key")
        return match


def main() -> None:
    key, digest = generate_api_key()
    print(f"key (give to the client, shown once): {key}")
    print(f"api_key_sha256 (put in the config):   {digest}")


if __name__ == "__main__":
    main()
