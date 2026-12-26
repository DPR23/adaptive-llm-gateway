"""How many requests per second one gateway process can take, and what stops it from taking more."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from bench.questions import Questions, cycle
from bench.stack import Gateway, Upstream, gateway, gateway_config, load, poisson, upstream
from bench.stats import LagWatch, show, spread, table

# Without an embedding there is no semantic lookup and no learned routing, so both are off.
NO_EMBEDDING: dict[str, Any] = {
    "cache": {"semantic": False},
    "routing": {"policy": "always_weak"},
}


@dataclass(frozen=True)
class Workload:
    start_rate: float
    # How long to hold each rate.
    seconds: float
    config: dict[str, Any] = field(default_factory=dict)
    # Every answer has 50 tokens. None: answered from the cache, without the upstream.
    pace: dict[str, float] | None = field(
        default_factory=lambda: {"first_token_s": 0.05, "tokens_per_s": 500}
    )

    @property
    def upstream_s(self) -> float:
        if self.pace is None:
            return 0.0
        return self.pace["first_token_s"] + 49 / self.pace["tokens_per_s"]


EXACT, PLAIN_MISS, SLOW_MISS, MISS = (
    "exact hits",
    "misses, no embedding",
    "misses, no embedding, 3 s answers",
    "misses",
)
WORKLOADS = {
    EXACT: Workload(1000, 3, pace=None),
    PLAIN_MISS: Workload(80, 3, NO_EMBEDDING),
    # The pace of a real model, which keeps twenty times as many streams open at once.
    SLOW_MISS: Workload(50, 8, NO_EMBEDDING, {"first_token_s": 0.5, "tokens_per_s": 20}),
    MISS: Workload(20, 5),
}
GROWTH = 1.4
# The gateway keeps up while every answer arrives and its p95 stays within this much of the p95 at
# the starting rate. A rate 4% above capacity builds a queue this long in 3 s.
LIMIT_MS = 100.0


def run(repeats: int, quick: bool, lag: LagWatch) -> dict[str, Any]:
    steps: list[dict[str, Any]] = []
    capacity: dict[str, list[dict[str, float | None]]] = {}
    per_token: list[dict[str, float | None]] = []
    for repeat in range(repeats):
        for name, workload in {PLAIN_MISS: WORKLOADS[PLAIN_MISS]} if quick else WORKLOADS.items():
            with upstream() as up, gateway(gateway_config(up, **workload.config)) as gw:
                search = _Search(name, repeat, up, gw, lag)
                found = capacity.setdefault(name, [])
                # Later repeats need not climb the whole way again.
                hint = 0.7 * (found[0]["rate_per_s"] or 0) if found else 0.0
                best = search.run(hint, refine=0 if quick else 2)
                steps += search.steps
                found.append({key: best[key] for key in _KEPT})
                if name == PLAIN_MISS:
                    per_token.append(_token_cost(up, gw, lag, search.questions))
    rows = [{"workload": name, **spread(found)} for name, found in capacity.items()]
    print("Highest rate at which the latency had not broken away")
    table(
        [
            *("workload", "req/s", "cores: event loop", "cores: other threads"),
            *("CPU ms per request", "new connections %"),
        ],
        [
            [
                *(row["workload"], show(row["rate_per_s"], 0)),
                *(show(row["loop_cores"], 2), show(row["thread_cores"], 2)),
                *(show(row["cpu_ms"], 2), show(row["new_connections_pct"], 0)),
            ]
            for row in rows
        ],
    )
    tokens = spread(per_token)
    print(
        f"  Event loop, CPU per miss: {show(tokens['fixed_ms'], 2)} ms"
        f" + {show(tokens['per_token_us'], 0)} us per answer token\n"
    )
    return {"capacity": rows, "loop_cpu_per_miss": tokens, "steps": steps}


_KEPT = (
    *("rate_per_s", "loop_cores", "thread_cores"),
    *("cpu_ms", "loop_cpu_ms", "thread_cpu_ms", "new_connections_pct"),
)


class _Search:
    """Raises the rate until the latency breaks away, then narrows down where that happened."""

    def __init__(self, name: str, repeat: int, up: Upstream, gw: Gateway, lag: LagWatch) -> None:
        self._name, self._repeat, self._up, self._gw, self._lag = name, repeat, up, gw, lag
        self._workload = WORKLOADS[name]
        self._pace = self._workload.pace or {}
        self._base_p95_ms: float | None = None
        self.questions = Questions(1000 + repeat)
        self.steps: list[dict[str, Any]] = []
        self._primed: list[str] = []
        if self._workload.pace is None:
            self._primed = self.questions.take(60)
            load(gw.port, [i / 20 for i in range(60)], self._primed)

    def run(self, hint: float, refine: int) -> dict[str, Any]:
        good, bad = self._step(self._workload.start_rate), None
        self._base_p95_ms = good["added_ms"]["p95"]
        if good["answered"] < 1 or good["loop_cores"] > 0.8:
            raise RuntimeError(f"{self._name}: this machine is too slow for the starting rate")
        while bad is None:
            step = self._step(max(hint, good["offered_per_s"] * GROWTH))
            good, bad = (step, None) if step["sustained"] else (good, step)
        for _ in range(refine):
            step = self._step(float(np.sqrt(good["offered_per_s"] * bad["offered_per_s"])))
            good, bad = (step, bad) if step["sustained"] else (good, step)
        return good

    def _step(self, rate: float) -> dict[str, Any]:
        seconds, upstream_s = self._workload.seconds, self._workload.upstream_s
        arrivals = poisson(rate, seconds, seed=len(self.steps) + 100 * self._repeat)
        count = len(arrivals)
        asked = cycle(self._primed, count) if self._primed else self.questions.take(count)
        connections, cpu = self._up.set(**self._pace), self._gw.cpu()
        # An answer that takes 5 s longer than it should is far past any useful limit.
        run = self._lag(
            load(
                self._gw.port,
                arrivals,
                asked,
                expected_latency_s=0.1 + upstream_s,
                drain_s=5 + upstream_s,
            )
        )
        used = {thread: s - cpu[thread] for thread, s in self._gw.cpu().items()}
        connections = self._up.set(**self._pace) - connections - 1
        # Until the first answers are due, only part of the work arrives. This is the part between.
        busy_s = float((run.due + run.latency).max() - run.due.min()) - upstream_s
        p50, p95, p99 = (np.percentile(run.latency, [50, 95, 99]) - upstream_s) * 1000
        limit_ms = LIMIT_MS + (self._base_p95_ms or p95)
        step = {
            "workload": self._name,
            "repeat": self._repeat,
            "offered_per_s": rate,
            "rate_per_s": count / seconds,
            "answered": float(run.ok.mean()),
            "added_ms": {"p50": float(p50), "p95": float(p95), "p99": float(p99)},
            "generator_lag_p99_ms": float(np.percentile(run.lag, 99)) * 1000,
            "loop_cores": used["loop"] / busy_s,
            "thread_cores": used["threads"] / busy_s,
            "cpu_ms": sum(used.values()) / count * 1000,
            "loop_cpu_ms": used["loop"] / count * 1000,
            "thread_cpu_ms": used["threads"] / count * 1000,
            "new_connections_pct": connections / count * 100,
            "sustained": bool(run.ok.all() and p95 <= limit_ms),
        }
        self.steps.append(step)
        return step


def _token_cost(
    up: Upstream, gw: Gateway, lag: LagWatch, questions: Questions
) -> dict[str, float | None]:
    """Fits CPU = fixed + tokens * slope through a short and a long answer."""
    short, long = 1, 101
    cpu_ms = {}
    for tokens in (short, long):
        up.set(tokens=tokens)
        arrivals = poisson(50, 3, seed=7)
        before = gw.cpu()["loop"]
        lag(load(gw.port, arrivals, questions.take(len(arrivals))))
        cpu_ms[tokens] = (gw.cpu()["loop"] - before) / len(arrivals) * 1000
    slope = (cpu_ms[long] - cpu_ms[short]) / (long - short)
    return {"per_token_us": slope * 1000, "fixed_ms": cpu_ms[short] - slope * short}
