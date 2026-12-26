from __future__ import annotations

import random

import pytest

from llmgate.resilience.backoff import retry_delay


def sample(
    failures: int, *, remaining_s: float = 1e9, retry_after: float | None = None, n: int = 2000
) -> list[float | None]:
    rng = random.Random(0)
    return [
        retry_delay(
            failures,
            base_s=0.1,
            cap_s=2.0,
            remaining_s=remaining_s,
            rng=rng,
            retry_after=retry_after,
        )
        for _ in range(n)
    ]


@pytest.mark.parametrize(
    ("failures", "ceiling"), [(1, 0.1), (2, 0.2), (3, 0.4), (5, 1.6), (6, 2.0), (12, 2.0)]
)
def test_full_jitter_fills_the_range_up_to_a_capped_doubling_ceiling(
    failures: int, ceiling: float
) -> None:
    delays = [d for d in sample(failures) if d is not None]
    assert len(delays) == 2000
    assert 0 <= min(delays) < 0.05 * ceiling
    assert 0.95 * ceiling < max(delays) <= ceiling


def test_retry_after_is_a_floor_with_jitter_on_top() -> None:
    delays = [d for d in sample(1, retry_after=5.0) if d is not None]
    assert min(delays) >= 5.0
    assert max(delays) <= 5.1
    assert len(set(delays)) > 1000


def test_no_retry_when_the_wait_does_not_fit() -> None:
    assert set(sample(1, retry_after=5.0, remaining_s=5.0)) == {None}
    delays = sample(1, remaining_s=0.05)
    assert None in delays
    assert all(d < 0.05 for d in delays if d is not None)


def test_no_retry_when_no_time_is_left() -> None:
    assert set(sample(1, remaining_s=0.0)) == {None}
