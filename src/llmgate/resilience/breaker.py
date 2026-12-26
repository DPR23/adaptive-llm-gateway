"""Circuit breaker: stop calling a model that keeps failing, then test it with one call at a time.

There are no locks: every transition happens between two awaits, so on one event loop it is atomic.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable
from enum import StrEnum

from llmgate.errors import ProviderError, ProviderRejected


class BreakerState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


def counts_as_failure(error: ProviderError) -> bool:
    """Everything but a rejected request, which says the client is wrong, not that the model is ill.

    Otherwise one tenant sending malformed requests could take a healthy model away from the rest.
    """
    return not isinstance(error, ProviderRejected)


class Permit:
    """Leave to make one call. Must be settled; settling it again does nothing."""

    __slots__ = ("_breaker", "_epoch", "_settled")

    def __init__(self, breaker: CircuitBreaker, epoch: int) -> None:
        self._breaker = breaker
        self._epoch = epoch
        self._settled = False

    def success(self) -> None:
        self._settle(failed=False)

    def failure(self) -> None:
        self._settle(failed=True)

    def release(self) -> None:
        """Ends the call without a verdict, e.g. because it was cancelled."""
        self._settle(failed=None)

    def answering(self) -> None:
        """A stream's first chunk arrived. Enough to pass a probe, but the call is not over yet.

        From here the client sets the pace, and a stalled client must not hold the only probe slot.
        """
        self._epoch = self._breaker._probe_answered(self._epoch)

    def _settle(self, *, failed: bool | None) -> None:
        if not self._settled:
            self._settled = True
            self._breaker._record(self._epoch, failed)


class CircuitBreaker:
    def __init__(
        self,
        *,
        window: int,
        min_calls: int,
        failure_ratio: float,
        open_s: float,
        clock: Callable[[], float] = time.monotonic,
        on_change: Callable[[BreakerState], None] = lambda _: None,
    ) -> None:
        if min_calls > window:
            raise ValueError("min_calls must not exceed window, or the breaker could never open")
        self._min_calls = min_calls
        self._failure_ratio = failure_ratio
        self._open_s = open_s
        self._clock = clock
        self._on_change = on_change
        self._state = BreakerState.CLOSED
        self._outcomes: deque[bool] = deque(maxlen=window)  # True is a failure
        self._opened_at = 0.0
        self._probing = False
        # Counts state changes, so that a call can tell whether it began under the current state.
        self._epoch = 0

    @property
    def state(self) -> BreakerState:
        # Checked on read, not only on a call: a replica that readiness checks took out of rotation
        # gets no calls, so it would otherwise report "open" forever.
        if self._state is BreakerState.OPEN and self.cooldown_s <= 0:
            self._move_to(BreakerState.HALF_OPEN)
        return self._state

    @property
    def cooldown_s(self) -> float:
        """Seconds until an open breaker allows a probe; 0 in the other states."""
        if self._state is not BreakerState.OPEN:
            return 0.0
        return max(0.0, self._opened_at + self._open_s - self._clock())

    def try_acquire(self) -> Permit | None:
        """None when the call must not be made."""
        state = self.state
        if state is BreakerState.OPEN or (state is BreakerState.HALF_OPEN and self._probing):
            return None
        self._probing = state is BreakerState.HALF_OPEN
        return Permit(self, self._epoch)

    def _probe_answered(self, epoch: int) -> int:
        if epoch == self._epoch and self._state is BreakerState.HALF_OPEN:
            self._move_to(BreakerState.CLOSED)
            return self._epoch
        return epoch

    def _record(self, epoch: int, failed: bool | None) -> None:
        # A call that began before the last state change says nothing about the model now. Without
        # this, a slow failure from before the outage would be mistaken for the probe's result.
        if epoch != self._epoch:
            return
        if self._state is BreakerState.HALF_OPEN:
            if failed is None:
                self._probing = False
            else:
                self._move_to(BreakerState.OPEN if failed else BreakerState.CLOSED)
        elif failed is not None:
            self._outcomes.append(failed)
            calls = len(self._outcomes)
            if calls >= self._min_calls and sum(self._outcomes) / calls >= self._failure_ratio:
                self._move_to(BreakerState.OPEN)

    def _move_to(self, state: BreakerState) -> None:
        self._state = state
        self._epoch += 1
        self._outcomes.clear()
        self._probing = False
        if state is BreakerState.OPEN:
            self._opened_at = self._clock()
        self._on_change(state)
