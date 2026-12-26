"""Behaviour only the in-process implementations have. What they share with the Redis ones is in
tests/integration/test_limits_token_bucket.py and test_limits_budget.py."""

import random
from fractions import Fraction

from llmgate.limits.budget import MemoryBudgetStore
from llmgate.limits.token_bucket import MemoryRateLimiter


class Clock:
    def __init__(self) -> None:
        self.us = 0

    def __call__(self) -> float:
        return self.us / 1_000_000


class TextbookBucket:
    """The usual formulation, a token count plus a timestamp, in exact fractions."""

    def __init__(self, capacity: int, refill_per_us: Fraction) -> None:
        self.capacity = capacity
        self.refill_per_us = refill_per_us
        self.tokens = Fraction(capacity)
        self.updated_us = 0

    def acquire(self, now_us: int, cost: int) -> tuple[bool, int]:
        refilled = (now_us - self.updated_us) * self.refill_per_us
        self.tokens = min(Fraction(self.capacity), self.tokens + refilled)
        self.updated_us = now_us
        allowed = self.tokens >= cost
        if allowed:
            self.tokens -= cost
        return allowed, int(self.tokens)


async def test_storing_only_the_time_when_full_is_still_a_token_bucket() -> None:
    rng = random.Random(7)
    clock = Clock()
    limiter = MemoryRateLimiter(clock=clock)
    textbook = TextbookBucket(capacity=10, refill_per_us=Fraction(1, 250_000))
    outcomes = {True: 0, False: 0}
    for _ in range(5000):
        clock.us += rng.choice([0, 1, rng.randrange(500_000), rng.randrange(1_000_000)])
        cost = rng.randint(1, 3)
        decision = await limiter.acquire("k", capacity=10, refill_per_s=4, cost=cost)
        assert (decision.allowed, decision.remaining) == textbook.acquire(clock.us, cost)
        outcomes[decision.allowed] += 1
    assert min(outcomes.values()) > 500


async def test_idle_buckets_are_evicted_so_memory_stays_bounded() -> None:
    clock = Clock()
    limiter = MemoryRateLimiter(clock=clock)
    largest = 0
    for i in range(20_000):
        clock.us += 10_000
        await limiter.acquire(f"key-{i}", capacity=5, refill_per_s=1)
        largest = max(largest, len(limiter._full_at))
    # Each bucket refills within 1 s, so about 100 of the 20,000 are live at any moment.
    assert largest <= 1024


async def test_eviction_keeps_buckets_that_are_still_refilling() -> None:
    clock = Clock()
    limiter = MemoryRateLimiter(clock=clock)
    for _ in range(5):
        await limiter.acquire("busy", capacity=5, refill_per_s=0.001)
    for i in range(3000):
        clock.us += 10_000
        await limiter.acquire(f"key-{i}", capacity=5, refill_per_s=1)
    assert len(limiter._full_at) < 3000
    assert not (await limiter.acquire("busy", capacity=5, refill_per_s=0.001)).allowed


async def test_budget_store_keeps_only_the_current_day() -> None:
    clock = Clock()
    store = MemoryBudgetStore(clock=clock)
    for day in range(3):
        clock.us = day * 86_400_000_000
        await store.add_nanousd(f"tenant-{day}", 1)
    assert store._spent == {"tenant-2": 1}
