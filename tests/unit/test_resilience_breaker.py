from __future__ import annotations

import heapq
import random

import pytest

from llmgate.config import ResilienceConfig
from llmgate.errors import (
    ProviderAuthFailed,
    ProviderError,
    ProviderRateLimited,
    ProviderRejected,
    ProviderTimeout,
    ProviderUnavailable,
)
from llmgate.resilience.breaker import CircuitBreaker, Permit, counts_as_failure


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def changes() -> list[str]:
    return []


@pytest.fixture
def breaker(clock: Clock, changes: list[str]) -> CircuitBreaker:
    return CircuitBreaker(
        window=4,
        min_calls=3,
        failure_ratio=0.5,
        open_s=10.0,
        clock=clock,
        on_change=lambda state: changes.append(state.value),
    )


def admit(breaker: CircuitBreaker) -> Permit:
    permit = breaker.try_acquire()
    assert permit is not None
    return permit


def trip(breaker: CircuitBreaker) -> None:
    for _ in range(3):
        admit(breaker).failure()
    assert breaker.state == "open"


def test_stays_closed_below_the_minimum_call_count(breaker: CircuitBreaker) -> None:
    admit(breaker).failure()
    admit(breaker).failure()
    assert breaker.state == "closed"
    admit(breaker).failure()
    assert breaker.state == "open"


def test_stays_closed_below_the_failure_ratio(breaker: CircuitBreaker) -> None:
    for _ in range(5):
        for failed in (True, False, False, False):
            permit = admit(breaker)
            permit.failure() if failed else permit.success()
    assert breaker.state == "closed"


def test_calls_still_running_count_as_not_failed(breaker: CircuitBreaker) -> None:
    # Fast failures come back before slow answers. Counted alone they would look like an outage.
    running = [admit(breaker) for _ in range(40)]
    for permit in running[::4]:
        permit.failure()
    assert breaker.state == "closed"


def test_failures_may_arrive_in_any_order(breaker: CircuitBreaker) -> None:
    calls = [admit(breaker) for _ in range(4)]
    calls[3].failure()
    calls[0].failure()
    assert breaker.state == "open"


def test_a_failure_from_before_the_window_is_ignored(breaker: CircuitBreaker) -> None:
    calls = [admit(breaker) for _ in range(9)]
    calls[8].failure()
    for old in calls[:5]:
        old.failure()
    assert breaker.state == "closed"
    calls[5].failure()
    assert breaker.state == "open"


@pytest.mark.parametrize(("failure_rate", "opens"), [(0.1, 0), (0.2, 0), (0.6, 20), (1.0, 20)])
def test_default_settings_under_load(failure_rate: float, opens: int) -> None:
    """1,000 calls start per second; failures take 0.1 s and answers 1 s. 20 seeded runs of 3 s."""
    settings = ResilienceConfig()

    def opened(seed: int) -> bool:
        rng, clock = random.Random(seed), Clock()
        breaker = CircuitBreaker(
            window=settings.breaker_window,
            min_calls=settings.breaker_min_calls,
            failure_ratio=settings.breaker_failure_ratio,
            open_s=settings.breaker_open_s,
            clock=clock,
        )
        running: list[tuple[float, int, Permit, bool]] = []
        for number in range(3000):
            start = number / 1000
            while running and running[0][0] <= start:
                _, _, permit, failed = heapq.heappop(running)
                permit.failure() if failed else permit.success()
            if breaker.state != "closed":
                return True
            failed = rng.random() < failure_rate
            took = (0.1 if failed else 1.0) * rng.uniform(0.8, 1.2)
            heapq.heappush(running, (start + took, number, admit(breaker), failed))
        return False

    assert sum(opened(seed) for seed in range(20)) == opens


def test_old_outcomes_leave_the_window(breaker: CircuitBreaker) -> None:
    admit(breaker).failure()
    for _ in range(4):
        admit(breaker).success()
    # Two failures in all, but only one within the last four calls.
    admit(breaker).failure()
    assert breaker.state == "closed"
    admit(breaker).failure()
    assert breaker.state == "open"


def test_open_refuses_until_the_cooldown_ends(breaker: CircuitBreaker, clock: Clock) -> None:
    trip(breaker)
    assert breaker.cooldown_s == 10.0
    clock.now += 9.99
    assert breaker.try_acquire() is None
    assert breaker.cooldown_s == pytest.approx(0.01)
    clock.now += 0.01
    assert breaker.try_acquire() is not None
    assert breaker.cooldown_s == 0.0


def test_state_reports_half_open_without_any_call(breaker: CircuitBreaker, clock: Clock) -> None:
    trip(breaker)
    clock.now += 10
    assert breaker.state == "half_open"


def test_half_open_admits_one_probe_at_a_time(breaker: CircuitBreaker, clock: Clock) -> None:
    trip(breaker)
    clock.now += 10
    probe = admit(breaker)
    assert [breaker.try_acquire() for _ in range(5)] == [None] * 5
    probe.success()
    assert breaker.state == "closed"
    assert breaker.try_acquire() is not None


def test_failed_probe_restarts_the_cooldown(breaker: CircuitBreaker, clock: Clock) -> None:
    trip(breaker)
    clock.now += 15
    admit(breaker).failure()
    assert breaker.state == "open"
    clock.now += 9
    assert breaker.try_acquire() is None
    clock.now += 1
    assert breaker.try_acquire() is not None


def test_released_probe_gives_its_slot_to_the_next_call(
    breaker: CircuitBreaker, clock: Clock
) -> None:
    trip(breaker)
    clock.now += 10
    admit(breaker).release()
    assert breaker.state == "half_open"
    admit(breaker).success()
    assert breaker.state == "closed"


def test_closing_forgets_the_failures_from_before(breaker: CircuitBreaker, clock: Clock) -> None:
    trip(breaker)
    clock.now += 10
    admit(breaker).success()
    admit(breaker).failure()
    admit(breaker).failure()
    assert breaker.state == "closed"


def test_a_released_call_is_not_a_failure(breaker: CircuitBreaker) -> None:
    for _ in range(10):
        admit(breaker).release()
    admit(breaker).failure()
    assert breaker.state == "closed"


def test_settling_twice_counts_once(breaker: CircuitBreaker) -> None:
    permit = admit(breaker)
    permit.failure()
    permit.failure()
    permit.success()
    permit.release()
    admit(breaker).failure()
    assert breaker.state == "closed"


@pytest.mark.parametrize("settle", [Permit.success, Permit.failure, Permit.release])
def test_a_call_from_before_the_trip_cannot_decide_or_free_the_probe(
    breaker: CircuitBreaker, clock: Clock, settle
) -> None:
    trip(breaker)
    slow = Permit(breaker, epoch=0, number=4)
    settle(slow)
    assert breaker.state == "open"

    slow_too = Permit(breaker, epoch=0, number=1)
    clock.now += 10
    admit(breaker)
    settle(slow_too)
    assert breaker.state == "half_open"
    assert breaker.try_acquire() is None


def test_answering_probe_closes_the_breaker_and_its_later_failure_still_counts(
    breaker: CircuitBreaker, clock: Clock
) -> None:
    trip(breaker)
    clock.now += 10
    probe = admit(breaker)
    probe.answering()
    assert breaker.state == "closed"
    probe.failure()
    admit(breaker).failure()
    assert breaker.state == "closed"
    admit(breaker).failure()
    assert breaker.state == "open"


def test_answering_changes_nothing_when_closed_or_stale(
    breaker: CircuitBreaker, clock: Clock
) -> None:
    admit(breaker).answering()
    assert breaker.state == "closed"
    trip_after = [admit(breaker) for _ in range(4)]
    stale = trip_after.pop()
    for permit in trip_after:
        permit.failure()
    assert breaker.state == "open"
    clock.now += 10
    admit(breaker)
    stale.answering()
    assert breaker.state == "half_open"


def test_reports_each_change_once(
    breaker: CircuitBreaker, clock: Clock, changes: list[str]
) -> None:
    trip(breaker)
    clock.now += 10
    _ = breaker.state, breaker.state
    admit(breaker).failure()
    clock.now += 10
    admit(breaker).success()
    assert changes == ["open", "half_open", "open", "half_open", "closed"]


def test_rejects_a_configuration_that_could_never_open() -> None:
    with pytest.raises(ValueError, match="min_calls"):
        CircuitBreaker(window=4, min_calls=5, failure_ratio=0.5, open_s=1.0)


@pytest.mark.parametrize(
    ("error", "counts"),
    [
        (ProviderTimeout(), True),
        (ProviderUnavailable(), True),
        (ProviderRateLimited(), True),
        (ProviderAuthFailed(), True),
        (ProviderError(), True),
        (ProviderRejected(), False),
    ],
)
def test_which_errors_count(error: ProviderError, counts: bool) -> None:
    assert counts_as_failure(error) is counts


@pytest.mark.parametrize("seed", range(20))
def test_random_interleavings_never_admit_two_probes_or_wedge(seed: int) -> None:
    rng = random.Random(seed)
    clock = Clock()
    breaker = CircuitBreaker(window=5, min_calls=3, failure_ratio=0.5, open_s=10.0, clock=clock)
    in_flight: list[tuple[Permit, bool]] = []
    probe_in_flight = False
    for _ in range(500):
        clock.now += rng.choice([0, 0, 1, 4])
        if in_flight and rng.random() < 0.55:
            permit, is_probe = in_flight.pop(rng.randrange(len(in_flight)))
            rng.choice([permit.success, permit.failure, permit.failure, permit.release])()
            probe_in_flight = probe_in_flight and not is_probe
        else:
            half_open = breaker.state == "half_open"
            permit = breaker.try_acquire()
            if half_open:
                assert (permit is None) == probe_in_flight
                probe_in_flight = True
            if permit is not None:
                in_flight.append((permit, half_open))
    for permit, _ in in_flight:
        permit.release()
    clock.now += 10
    assert breaker.try_acquire() is not None
