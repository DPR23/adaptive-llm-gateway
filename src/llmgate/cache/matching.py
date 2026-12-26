"""Rules both cache backends share: what counts as a match, and what happens on failure."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager

from llmgate.config import CacheConfig
from llmgate.interfaces import CacheHit

logger = logging.getLogger(__name__)

Guard = Callable[[str, str], str | None]

# How many neighbours to try when the guard vetoes the closest one.
MAX_CANDIDATES = 5

# A float32 dot product can land just below the true cosine: 0.9 is stored as 0.89999998.
_ROUNDING = 1e-6


def first_safe(
    query: str, candidates: Iterable[CacheHit], cfg: CacheConfig, guard: Guard
) -> CacheHit | None:
    """The best candidate that is similar enough and passes the guard. Expects best first."""
    for hit in candidates:
        # Written so that a NaN similarity (from an all-zero vector) is rejected too.
        if not hit.similarity >= cfg.similarity_threshold - _ROUNDING:
            return None
        if not cfg.guards or guard(query, hit.matched_text) is None:
            return hit
    return None


@contextmanager
def failure_is_miss(operation: str) -> Iterator[None]:
    """Swallow and log any error: a broken cache may cost money but must not fail a request."""
    try:
        yield
    except Exception as error:
        # Only the type: database errors quote the offending value, which here is a prompt.
        logger.warning("cache %s failed: %s", operation, type(error).__name__)
