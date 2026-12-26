from __future__ import annotations

import logging
import math

import pytest
from prometheus_client import CollectorRegistry
from prometheus_client.parser import text_string_to_metric_families

from llmgate.interfaces import Telemetry
from llmgate.observability import PrometheusTelemetry
from llmgate.types import (
    AttemptRecord,
    CacheOutcome,
    RequestRecord,
    RouteDecision,
    Tier,
    Usage,
)


def routed(tier: Tier = Tier.STRONG, score: float | None = 0.7) -> RequestRecord:
    return RequestRecord(
        request_id="req-1",
        tenant="acme",
        requested_model="auto",
        model="large-1",
        provider="mock-a",
        route=RouteDecision(tier=tier, policy="learned", score=score, threshold=0.4),
        usage=Usage(prompt_tokens=1000, completion_tokens=100),
        cost_nanousd=6_000_000,
        baseline_cost_nanousd=6_000_000,
        latency_s=1.5,
        ttft_s=0.4,
        overhead_s=0.007,
    )


def value(telemetry: PrometheusTelemetry, name: str, **labels: str) -> float | None:
    return telemetry.registry.get_sample_value(name, labels)


def test_a_routed_request_is_counted_with_its_cost_tokens_and_score() -> None:
    telemetry = PrometheusTelemetry()
    telemetry.request_finished(routed())

    labels = {"status": "200", "tier": "strong", "cache": "miss"}
    assert value(telemetry, "llmgate_requests_total", **labels) == 1
    assert value(telemetry, "llmgate_cost_usd_total", model="large-1") == pytest.approx(0.006)
    assert value(telemetry, "llmgate_baseline_cost_usd_total", cache="miss") == pytest.approx(0.006)
    tokens = {"model": "large-1", "cache": "miss"}
    assert value(telemetry, "llmgate_tokens_total", kind="prompt", **tokens) == 1000
    assert value(telemetry, "llmgate_tokens_total", kind="completion", **tokens) == 100
    assert value(telemetry, "llmgate_router_score_sum") == pytest.approx(0.7)
    route = {"policy": "learned", "tier": "strong", "scored": "true"}
    assert value(telemetry, "llmgate_route_decisions_total", **route) == 1


def test_durations_land_in_buckets_that_resolve_them() -> None:
    telemetry = PrometheusTelemetry()
    telemetry.request_finished(routed())

    def in_bucket(name: str, lower: str, upper: str) -> bool:
        below = value(telemetry, f"{name}_bucket", cache="miss", le=lower)
        return below == 0 and value(telemetry, f"{name}_bucket", cache="miss", le=upper) == 1

    assert in_bucket("llmgate_request_duration_seconds", "1.0", "2.0")
    assert in_bucket("llmgate_time_to_first_token_seconds", "0.3", "0.5")
    assert in_bucket("llmgate_gateway_overhead_seconds", "0.005", "0.0075")


def test_a_cache_hit_adds_baseline_but_no_cost_so_savings_are_visible() -> None:
    telemetry = PrometheusTelemetry()
    record = routed()
    record.cache, record.route, record.cost_nanousd = CacheOutcome.SEMANTIC, None, 0
    telemetry.request_finished(record)

    assert value(telemetry, "llmgate_cost_usd_total", model="large-1") is None
    assert value(telemetry, "llmgate_baseline_cost_usd_total", cache="semantic") == 0.006
    labels = {"status": "200", "tier": "none", "cache": "semantic"}
    assert value(telemetry, "llmgate_requests_total", **labels) == 1


def test_a_router_fallback_is_distinguishable_from_a_scored_decision() -> None:
    telemetry = PrometheusTelemetry()
    telemetry.request_finished(routed(score=None))

    route = {"policy": "learned", "tier": "strong", "scored": "false"}
    assert value(telemetry, "llmgate_route_decisions_total", **route) == 1
    assert value(telemetry, "llmgate_router_score_count") == 0


def test_attempts_are_counted_once_even_though_the_request_record_repeats_them() -> None:
    telemetry = PrometheusTelemetry()
    attempt = AttemptRecord("small-1", "mock-a", "provider_timeout", latency_s=2.0)
    telemetry.attempt_finished(attempt)
    record = routed()
    record.attempts = [attempt]
    telemetry.request_finished(record)

    labels = {"model": "small-1", "outcome": "provider_timeout"}
    assert value(telemetry, "llmgate_upstream_attempts_total", **labels) == 1


def test_breaker_states_are_ordered_by_severity() -> None:
    telemetry = PrometheusTelemetry()
    seen = []
    for state in ("closed", "half_open", "open"):
        telemetry.breaker_changed("small-1", state)
        seen.append(value(telemetry, "llmgate_breaker_state", model="small-1"))
    assert seen == [0, 1, 2]


def test_cache_lookup_and_dropped_log_records() -> None:
    telemetry = PrometheusTelemetry()
    telemetry.cache_lookup(CacheOutcome.EXACT, 0.0002)
    telemetry.request_log_dropped(3)
    assert value(telemetry, "llmgate_cache_lookup_seconds_count", outcome="exact") == 1
    assert value(telemetry, "llmgate_request_log_dropped_total") == 3


def test_drift_is_nan_until_measured_so_it_cannot_read_as_no_drift() -> None:
    telemetry = PrometheusTelemetry()
    names = ("llmgate_router_drift_psi", "llmgate_router_drift_noise_floor")
    for name in names:
        before = value(telemetry, name)
        assert before is not None and math.isnan(before)
    telemetry.set_drift(0.31, 0.045)
    assert [value(telemetry, name) for name in names] == [0.31, 0.045]


@pytest.mark.parametrize(
    ("tier", "cache"),
    [("weak", "miss"), ("strong", "bypass"), ("none", "exact"), ("none", "semantic")],
)
def test_successful_requests_start_at_zero_so_that_rate_sees_the_first(
    tier: str, cache: str
) -> None:
    telemetry = PrometheusTelemetry()
    labels = {"status": "200", "tier": tier, "cache": cache}
    assert value(telemetry, "llmgate_requests_total", **labels) == 0
    assert value(telemetry, "llmgate_request_duration_seconds_count", cache=cache) == 0


def test_client_controlled_values_never_become_series() -> None:
    telemetry = PrometheusTelemetry()
    for i in range(50):
        record = routed()
        record.request_id, record.requested_model = f"req-{i}", f"model-from-client-{i}"
        record.tenant = f"tenant-{i}"
        telemetry.request_finished(record)
    text = telemetry.render()[0].decode()
    assert "from-client" not in text and "req-" not in text and "tenant-" not in text


def test_two_apps_in_one_process_do_not_share_counts() -> None:
    first, second = PrometheusTelemetry(), PrometheusTelemetry()
    first.request_log_dropped(1)
    assert value(second, "llmgate_request_log_dropped_total") == 0


def test_a_given_registry_is_used() -> None:
    registry = CollectorRegistry()
    assert PrometheusTelemetry(registry).registry is registry


def test_a_telemetry_bug_is_logged_and_never_reaches_the_request(
    caplog: pytest.LogCaptureFixture,
) -> None:
    telemetry = PrometheusTelemetry()
    with caplog.at_level(logging.ERROR):
        telemetry.request_finished(None)  # type: ignore[arg-type]
        telemetry.attempt_finished(None)  # type: ignore[arg-type]
        telemetry.breaker_changed("small-1", "no-such-state")
        telemetry.cache_lookup(None, 0.1)  # type: ignore[arg-type]
        telemetry.set_drift("high", 0.1)  # type: ignore[arg-type]
        telemetry.request_log_dropped(-1)
    assert len(caplog.records) == 6


def test_render_is_valid_exposition_text_and_matches_the_interface() -> None:
    telemetry = PrometheusTelemetry()
    used: Telemetry = telemetry
    used.request_finished(routed())
    body, content_type = telemetry.render()
    assert content_type.startswith("text/plain")
    names = {family.name for family in text_string_to_metric_families(body.decode())}
    assert "llmgate_requests" in names
