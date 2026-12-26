"""A renamed metric breaks dashboards and alerts silently: they just go empty. Catch it here."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path

import pytest
import yaml

from llmgate.observability import PrometheusTelemetry
from llmgate.types import AttemptRecord, CacheOutcome, RequestRecord, RouteDecision, Tier, Usage

DEPLOY = Path(__file__).parents[2] / "deploy"
SELECTOR = re.compile(r"\b(llmgate_\w+)(?:\{([^}]*)\})?")
LABEL = re.compile(r"(\w+)\s*(?:=~|!~|!=|=)")
GROUPING = re.compile(r"\bby\s*\(([^)]*)\)")


def exported() -> dict[str, set[str]]:
    """Every sample name a fully used gateway exports, with its label names."""
    telemetry = PrometheusTelemetry()
    telemetry.request_finished(
        RequestRecord(
            request_id="r",
            tenant="t",
            requested_model="auto",
            model="m",
            route=RouteDecision(Tier.WEAK, "learned", score=0.1),
            usage=Usage(1, 1),
            cost_nanousd=1,
            baseline_cost_nanousd=1,
            ttft_s=0.1,
        )
    )
    telemetry.attempt_finished(AttemptRecord("m", "p", "ok", 0.1))
    telemetry.breaker_changed("m", "open")
    telemetry.cache_lookup(CacheOutcome.MISS, 0.001)
    return {
        sample.name: set(sample.labels)
        for family in telemetry.registry.collect()
        for sample in family.samples
    }


def expressions() -> Iterator[tuple[str, str]]:
    for path in sorted((DEPLOY / "grafana" / "dashboards").glob("*.json")):
        for panel in json.loads(path.read_text())["panels"]:
            for target in panel.get("targets", []):
                yield f"{path.name}: {panel['title']}", target["expr"]
    alerts = yaml.safe_load((DEPLOY / "prometheus" / "alerts.yml").read_text())
    for group in alerts["groups"]:
        for rule in group["rules"]:
            yield f"alerts.yml: {rule['alert']}", rule["expr"]


CASES = list(expressions())


@pytest.mark.parametrize(("where", "expr"), CASES, ids=[where for where, _ in CASES])
def test_expression_uses_only_exported_metrics_and_labels(where: str, expr: str) -> None:
    known = exported()
    used = SELECTOR.findall(expr)
    assert used or "up{" in expr, "no metric found in the expression"
    available: set[str] = set()
    for name, matchers in used:
        assert name in known, f"{name} is not exported"
        assert set(LABEL.findall(matchers)) <= known[name], f"unknown label in {name}{{{matchers}}}"
        available |= known[name]
    for labels in GROUPING.findall(expr):
        assert {label.strip() for label in labels.split(",")} <= available


def test_both_files_were_found() -> None:
    assert len({where.split(":")[0] for where, _ in CASES}) == 2
