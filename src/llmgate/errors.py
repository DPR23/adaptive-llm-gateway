"""Error hierarchy.

Two properties drive behaviour elsewhere: ``http_status`` decides what the client sees, and
``retryable`` decides whether the resilience layer may try again or fail over.
"""

from __future__ import annotations

from llmgate.types import AttemptRecord


class GatewayError(Exception):
    http_status: int = 500
    code: str = "internal_error"
    retryable: bool = False

    def __init__(self, message: str = "", *, retry_after: float | None = None) -> None:
        super().__init__(message or self.code)
        self.message = message or self.code
        self.retry_after = retry_after
        # Upstream calls made before giving up, so a failed request is recorded in full.
        self.attempts: list[AttemptRecord] = []


# --- caused by the client -------------------------------------------------------------------


class InvalidRequest(GatewayError):
    http_status = 400
    code = "invalid_request"


class AuthenticationFailed(GatewayError):
    http_status = 401
    code = "authentication_failed"


class ModelNotFound(GatewayError):
    http_status = 404
    code = "model_not_found"


class RateLimitExceeded(GatewayError):
    http_status = 429
    code = "rate_limit_exceeded"


class BudgetExceeded(GatewayError):
    http_status = 402
    code = "budget_exceeded"


# --- caused by an upstream ------------------------------------------------------------------


class ProviderError(GatewayError):
    http_status = 502
    code = "provider_error"


class ProviderTimeout(ProviderError):
    http_status = 504
    code = "provider_timeout"
    retryable = True


class ProviderUnavailable(ProviderError):
    """Connection failure or 5xx."""

    http_status = 502
    code = "provider_unavailable"
    retryable = True


class ProviderRateLimited(ProviderError):
    http_status = 503
    code = "provider_rate_limited"
    retryable = True


class ProviderRejected(ProviderError):
    """The upstream refused the request itself (4xx). Retrying the same body cannot help."""

    http_status = 400
    code = "provider_rejected"


class ProviderAuthFailed(ProviderError):
    """Our upstream credentials are wrong. Not worth a retry, but another provider may work."""

    http_status = 502
    code = "provider_auth_failed"


class StreamInterrupted(ProviderError):
    """The upstream died after the first token reached the client, so failover is impossible."""

    http_status = 502
    code = "stream_interrupted"


class CircuitOpen(ProviderError):
    http_status = 503
    code = "circuit_open"


class AllProvidersFailed(GatewayError):
    http_status = 503
    code = "all_providers_failed"
