from typing import TYPE_CHECKING, Any

from llmgate.limits.budget import MemoryBudgetStore, RedisBudgetStore
from llmgate.limits.token_bucket import MemoryRateLimiter, RedisRateLimiter

if TYPE_CHECKING:
    from llmgate.limits.auth import Authenticator

__all__ = [
    "Authenticator",
    "MemoryBudgetStore",
    "MemoryRateLimiter",
    "RedisBudgetStore",
    "RedisRateLimiter",
]


def __getattr__(name: str) -> Any:
    # Imported on first use: an eager import would make `python -m llmgate.limits.auth` load that
    # module twice and print a RuntimeWarning.
    if name == "Authenticator":
        from llmgate.limits.auth import Authenticator

        return Authenticator
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
