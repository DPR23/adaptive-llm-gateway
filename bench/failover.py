"""What clients see while the preferred model is broken, with and without the resilience layer."""

from __future__ import annotations

import json
import time
from collections import defaultdict
from typing import Any

import numpy as np

from bench.questions import Questions
from bench.stack import (
    Gateway,
    Run,
    Upstream,
    gateway,
    gateway_config,
    poisson,
    start_load,
    upstream,
)
from bench.stats import LagWatch, show, spread, table

RATE = 50
HEALTHY_S = 1.0
READ_TIMEOUT_S, BREAKER_OPEN_S = 3.0, 2.0
# By name: the fault of the first provider, how long it lasts, and how long to watch the recovery.
# A probe sent just before a hang ends still waits for its timeout, and then the breaker pauses.
FAULTS: dict[str, tuple[dict[str, dict[str, float]], float, float]] = {
    "10% fail": ({"fail": {"mock-a": 0.1}}, 4, 1),
    "50% fail": ({"fail": {"mock-a": 0.5}}, 4, 3),
    "100% fail": ({"fail": {"mock-a": 1.0}}, 4, 3),
    "hangs": ({"hang": {"mock-a": 1.0}}, 6, 6),
}
PRIMARY = "small-1"
WITH, WITHOUT = "with", "without"
RESILIENCE: dict[str, dict[str, Any]] = {
    # The shipped defaults, except for a shorter pause so that a run shows the recovery.
    WITH: {"breaker_open_s": BREAKER_OPEN_S},
    # One attempt, and a failure ratio above 1 is never reached, so the breaker stays closed.
    WITHOUT: {"max_attempts": 1, "breaker_failure_ratio": 2.0},
}


def run(repeats: int, quick: bool, lag: LagWatch) -> dict[str, Any]:
    faults = {name: FAULTS[name] for name in (("100% fail",) if quick else FAULTS)}
    cells: defaultdict[tuple[str, str], list[dict[str, float | None]]] = defaultdict(list)
    timelines: dict[str, Any] = {}
    with upstream() as up:
        for repeat in range(repeats):
            for name, fault in faults.items():
                for arm, resilience in RESILIENCE.items():
                    config = gateway_config(up, resilience=resilience)
                    config["routing"] = {"policy": "always_weak"}
                    for provider in config["providers"].values():
                        provider["read_timeout_s"] = READ_TIMEOUT_S
                    with gateway(config) as gw:
                        cell, timeline = _one(up, gw, fault, arm, repeat, lag)
                    cells[name, arm].append(cell)
                    timelines.setdefault(f"{name}, {arm}", timeline)
    rows = [
        {"fault": name, "resilience": arm, **spread(values)}
        for (name, arm), values in cells.items()
    ]
    print(f"Clients during a fault of the preferred provider, at {RATE} requests per second")
    table(
        [
            *("fault", "resilience", "success %", "p50 ms", "p99 ms", "over 1 s %"),
            *("breaker opens after s", "back on primary after s"),
        ],
        [
            [
                *(row["fault"], row["resilience"], show(row["success_pct"], 1)),
                *(show(row["p50_ms"], 0), show(row["p99_ms"], 0)),
                show(row["slower_than_1s_pct"], 0),
                *(show(row["opened_after_s"], 2), show(row["primary_again_after_s"], 2)),
            ]
            for row in rows
        ],
    )
    settings = {
        "rate_per_s": RATE,
        "read_timeout_s": READ_TIMEOUT_S,
        "resilience": RESILIENCE,
        "fault_s": {name: fault_s for name, (_, fault_s, _) in FAULTS.items()},
    }
    return {"rows": rows, "settings": settings, "timelines": timelines}


def _one(
    up: Upstream,
    gw: Gateway,
    fault: tuple[dict[str, Any], float, float],
    arm: str,
    repeat: int,
    lag: LagWatch,
) -> tuple[dict[str, float | None], Any]:
    settings, fault_s, recovery_s = fault
    up.set()
    arrivals = poisson(RATE, HEALTHY_S + fault_s + recovery_s, seed=repeat)
    load = start_load(
        gw.port,
        arrivals,
        Questions(repeat).take(len(arrivals)),
        expected_latency_s=1.0,
        # No cache, so that every request needs an upstream. Without resilience, name one model:
        # an alias has no fallback.
        cache=False,
        model="auto" if arm == WITH else PRIMARY,
    )
    begins, ends = load.start + HEALTHY_S, load.start + HEALTHY_S + fault_s
    _sleep_until(begins)
    up.set(**settings)
    # Taken after the call: the fault began at some point before this.
    begins = time.monotonic()
    opened: float | None = None
    while (now := time.monotonic()) < ends:
        if opened is None and json.loads(gw.get("/readyz"))["breakers"][PRIMARY] == "open":
            opened = now - begins
        time.sleep(0.02)
    up.set()
    ends = time.monotonic()
    run = lag(load.result())

    during = (run.due >= begins) & (run.due < ends)
    after = run.due >= ends
    primary_after = run.due[after & run.ok & (run.model == PRIMARY)]
    p50, p99 = np.percentile(run.latency[during], [50, 99]) * 1000
    cell = {
        "success_pct": float(run.ok[during].mean()) * 100,
        "p50_ms": float(p50),
        "p99_ms": float(p99),
        "slower_than_1s_pct": float((run.latency[during] > 1).mean()) * 100,
        "opened_after_s": opened,
        "primary_again_after_s": (
            float(primary_after.min() - ends) if opened is not None and len(primary_after) else None
        ),
        "success_after_pct": float(run.ok[after].mean()) * 100,
    }
    return cell, _timeline(run, begins, ends)


def _timeline(run: Run, begins: float, ends: float) -> dict[str, Any]:
    """One repeat, request by request, with the fault starting at 0."""
    return {
        "fault_s": round(ends - begins, 3),
        "due_s": np.round(run.due - begins, 3).tolist(),
        "latency_ms": np.round(run.latency * 1000, 1).tolist(),
        "ok": run.ok.tolist(),
        "model": run.model.tolist(),
    }


def _sleep_until(moment: float) -> None:
    time.sleep(max(0.0, moment - time.monotonic()))
