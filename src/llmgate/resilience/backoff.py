"""How long to wait before trying the same model again."""

from __future__ import annotations

import random


def retry_delay(
    failures: int,
    *,
    base_s: float,
    cap_s: float,
    remaining_s: float,
    rng: random.Random,
    retry_after: float | None = None,
) -> float | None:
    """Exponential backoff with full jitter. None when the wait would use up the remaining time.

    Jitter goes on top of retry_after, not under it: every client the provider turned away was
    given the same number, and they must not all come back at the same moment.
    """
    ceiling = min(cap_s, base_s * 2 ** (failures - 1))
    delay = (retry_after or 0.0) + rng.uniform(0.0, ceiling)
    return delay if delay < remaining_s else None
