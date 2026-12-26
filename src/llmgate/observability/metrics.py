"""Prometheus metrics. Label values come from the config or a fixed set, never from a client."""

from __future__ import annotations

import functools
import logging
import math
from collections.abc import Callable

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

from llmgate.types import NANOUSD_PER_USD, AttemptRecord, CacheOutcome, RequestRecord, Tier

logger = logging.getLogger(__name__)

# From a cache hit (milliseconds) to a long generation (minutes), roughly doubling each step.
LATENCY_BUCKETS_S = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 15, 30, 60, 120)
TTFT_BUCKETS_S = (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3, 5, 10, 20, 60)
# Dense from 1 to 30 ms: an exact hit takes a few milliseconds, embedding a prompt takes more.
OVERHEAD_BUCKETS_S = (
    *(0.0005, 0.001, 0.002, 0.003, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03),
    *(0.05, 0.075, 0.1, 0.25, 0.5, 1),
)
LOOKUP_BUCKETS_S = (0.0001, 0.00025, 0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 1)
# Fine below 0.5: calibrated scores stay near the share of prompts that only strong gets right.
SCORE_BUCKETS = (*(i / 50 for i in range(1, 26)), 0.6, 0.7, 0.8, 0.9, 1)

# Ordered by severity, so max() across replicas is the worst state any of them sees.
BREAKER_STATES = {"closed": 0, "half_open": 1, "open": 2}
NONE = "none"


def _never_raise[**P](method: Callable[P, None]) -> Callable[P, None]:
    @functools.wraps(method)
    def guarded(*args: P.args, **kwargs: P.kwargs) -> None:
        try:
            method(*args, **kwargs)
        except Exception:
            logger.exception("telemetry failed in %s", method.__qualname__)

    return guarded


class PrometheusTelemetry:
    """Implements llmgate.interfaces.Telemetry."""

    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        # The library's global registry would make a second app in one process fail to start.
        self.registry = registry or CollectorRegistry()
        r = self.registry
        self._requests = Counter(
            "llmgate_requests",
            "Finished requests. tier is 'none' when nothing was routed.",
            ["status", "tier", "cache"],
            registry=r,
        )
        self._latency = Histogram(
            "llmgate_request_duration_seconds",
            "Time from request received to last byte sent.",
            ["cache"],
            buckets=LATENCY_BUCKETS_S,
            registry=r,
        )
        self._ttft = Histogram(
            "llmgate_time_to_first_token_seconds",
            "Time from request received to first streamed token.",
            ["cache"],
            buckets=TTFT_BUCKETS_S,
            registry=r,
        )
        self._overhead = Histogram(
            "llmgate_gateway_overhead_seconds",
            "Request time not spent waiting for an upstream.",
            ["cache"],
            buckets=OVERHEAD_BUCKETS_S,
            registry=r,
        )
        self._tokens = Counter(
            "llmgate_tokens",
            "Tokens served, including tokens answered from the cache.",
            ["model", "kind", "cache"],
            registry=r,
        )
        self._cost = Counter(
            "llmgate_cost_usd", "Upstream spend in US dollars.", ["model"], registry=r
        )
        # Split by cache outcome so savings can be attributed to caching or to routing.
        self._baseline = Counter(
            "llmgate_baseline_cost_usd",
            "What the same tokens would have cost on the primary strong model.",
            ["cache"],
            registry=r,
        )
        self._attempts = Counter(
            "llmgate_upstream_attempts",
            "Calls to upstream models, retries included. outcome is 'ok' or an error code.",
            ["model", "outcome"],
            registry=r,
        )
        self._breaker = Gauge(
            "llmgate_breaker_state",
            "Circuit breaker: 0 closed, 1 half-open, 2 open.",
            ["model"],
            registry=r,
        )
        self._lookup = Histogram(
            "llmgate_cache_lookup_seconds",
            "Time spent looking in the response cache.",
            ["outcome"],
            buckets=LOOKUP_BUCKETS_S,
            registry=r,
        )
        self._routes = Counter(
            "llmgate_route_decisions",
            "Routing decisions. scored is 'false' when the policy used no model score.",
            ["policy", "tier", "scored"],
            registry=r,
        )
        self._score = Histogram(
            "llmgate_router_score",
            "Router scores: P(only the strong model is right).",
            buckets=SCORE_BUCKETS,
            registry=r,
        )
        self._drift = Gauge(
            "llmgate_router_drift_psi",
            "Population stability index of recent router scores. NaN until a window is full.",
            registry=r,
        )
        self._drift_floor = Gauge(
            "llmgate_router_drift_noise_floor",
            "What the PSI stays below without any drift, given the window and reference sizes.",
            registry=r,
        )
        # Gauges start at 0, which here would claim "no drift" before anything was measured.
        self._drift.set(math.nan)
        self._drift_floor.set(math.nan)
        self._log_dropped = Counter(
            "llmgate_request_log_dropped",
            "Request records lost before reaching Postgres.",
            registry=r,
        )
        self._start_at_zero()

    def _start_at_zero(self) -> None:
        """rate() misses the increase that creates a series, which hides the first request.

        Only for labels known here: models come from the config and appear on first use.
        """
        for outcome in CacheOutcome:
            hit = outcome in (CacheOutcome.EXACT, CacheOutcome.SEMANTIC)
            for tier in (NONE,) if hit else tuple(Tier):
                self._requests.labels("200", tier, outcome.value)
            self._latency.labels(outcome.value)
            self._overhead.labels(outcome.value)
            self._baseline.labels(outcome.value)

    @_never_raise
    def request_finished(self, record: RequestRecord) -> None:
        cache = record.cache.value
        route = record.route
        self._requests.labels(str(record.status), route.tier.value if route else NONE, cache).inc()
        self._latency.labels(cache).observe(record.latency_s)
        self._overhead.labels(cache).observe(record.overhead_s)
        if record.ttft_s is not None:
            self._ttft.labels(cache).observe(record.ttft_s)

        model = record.model or NONE
        for kind, count in (
            ("prompt", record.usage.prompt_tokens),
            ("completion", record.usage.completion_tokens),
        ):
            if count:
                self._tokens.labels(model, kind, cache).inc(count)
        if record.cost_nanousd:
            self._cost.labels(model).inc(record.cost_nanousd / NANOUSD_PER_USD)
        if record.baseline_cost_nanousd:
            self._baseline.labels(cache).inc(record.baseline_cost_nanousd / NANOUSD_PER_USD)

        if route is not None:
            scored = "false" if route.score is None else "true"
            self._routes.labels(route.policy, route.tier.value, scored).inc()
            if route.score is not None:
                self._score.observe(route.score)

    @_never_raise
    def attempt_finished(self, record: AttemptRecord) -> None:
        self._attempts.labels(record.model, record.outcome).inc()

    @_never_raise
    def breaker_changed(self, model: str, state: str) -> None:
        self._breaker.labels(model).set(BREAKER_STATES[state])

    @_never_raise
    def cache_lookup(self, outcome: CacheOutcome, seconds: float) -> None:
        self._lookup.labels(outcome.value).observe(seconds)

    @_never_raise
    def set_drift(self, psi: float, threshold: float) -> None:
        self._drift.set(psi)
        self._drift_floor.set(threshold)

    @_never_raise
    def request_log_dropped(self, count: int) -> None:
        self._log_dropped.inc(count)

    def render(self) -> tuple[bytes, str]:
        return generate_latest(self.registry), CONTENT_TYPE_LATEST
