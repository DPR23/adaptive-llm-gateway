"""What the gateway adds to a request: latency through it minus latency straight to the upstream."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from bench.questions import REWORDINGS, Questions, cycle
from bench.stack import Floats, Run, gateway, gateway_config, load, poisson, upstream
from bench.stats import PERCENTILES, LagWatch, percentiles_ms, show, table

EMBEDDING_RATES = {20: 8, 40: 5}  # requests per second: seconds
EXACT_RATES = {100: 2, 400: 2, 1000: 2}
DIRECT = "/mock-a/v1/chat/completions"
JSON, STREAM = "JSON, whole answer", "stream, first token"

Case = tuple[str, int, str]


def run(repeats: int, quick: bool, lag: LagWatch) -> dict[str, Any]:
    embedding_rates = {20: 3} if quick else EMBEDDING_RATES
    exact_rates = {100: 1} if quick else EXACT_RATES
    through: defaultdict[Case, list[Floats]] = defaultdict(list)
    direct: defaultdict[Case, list[Floats]] = defaultdict(list)
    asked = unplanned = 0

    def keep(kind: str, rate: int, run: Run) -> None:
        """Requests that the cache handled differently than planned are counted, not measured."""
        nonlocal asked, unplanned
        planned = run.ok & (run.cache == kind)
        asked += len(planned)
        unplanned += int((~planned).sum())
        for shape, times in _by_shape(run, planned).items():
            through[kind, rate, shape].append(times)

    for repeat in range(repeats):
        # A new gateway process every time: two starts of the same program can differ in speed.
        with upstream() as up, gateway(gateway_config(up)) as gw:
            questions = Questions(repeat)

            up.set(first_token_s=0, tokens=1)
            arrivals = poisson(100, 1, seed=repeat)
            floor = lag(load(up.port, arrivals, questions.take(len(arrivals)), path=DIRECT))
            through["harness", 100, JSON].append(floor.latency)
            up.set()

            primed: list[str] = []
            for rate, seconds in embedding_rates.items():
                arrivals = poisson(rate, seconds, seed=100 + repeat)
                fresh, streams = questions.take(len(arrivals)), _alternate(arrivals)
                base = lag(load(up.port, arrivals, fresh, path=DIRECT, streams=streams))
                for shape, times in _by_shape(base, base.ok).items():
                    direct["miss", rate, shape].append(times)
                keep("miss", rate, lag(load(gw.port, arrivals, fresh, streams=streams)))
                primed += fresh

            for rate, seconds in embedding_rates.items():
                arrivals = poisson(rate, seconds, seed=200 + repeat)
                reworded = [
                    REWORDINGS[i % len(REWORDINGS)].format(question)
                    for i, question in enumerate(cycle(primed, len(arrivals)))
                ]
                streams = _alternate(arrivals)
                keep("semantic", rate, lag(load(gw.port, arrivals, reworded, streams=streams)))

            for rate, seconds in exact_rates.items():
                arrivals = poisson(rate, seconds, seed=300 + repeat)
                again, streams = cycle(primed, len(arrivals)), _alternate(arrivals)
                keep("exact", rate, lag(load(gw.port, arrivals, again, streams=streams)))

    rows = [
        {
            "kind": kind,
            "rate_per_s": rate,
            "shape": shape,
            "added_ms": percentiles_ms(times, minus=direct.get((kind, rate, shape), ())),
        }
        for (kind, rate, shape), times in through.items()
    ]
    print("Added by the gateway, ms. 'harness' is a trivial request straight to the upstream.")
    table(
        ["kind", "req/s", "shape", *PERCENTILES, "samples"],
        [
            [
                *(row["kind"], row["rate_per_s"], row["shape"]),
                *(show(row["added_ms"][p], 2) for p in PERCENTILES),
                row["added_ms"]["samples"],
            ]
            for row in rows
        ],
    )
    return {"rows": rows, "requests": asked, "not_answered_as_planned": unplanned}


def _alternate(arrivals: list[float]) -> list[bool]:
    return [i % 2 == 0 for i in range(len(arrivals))]


def _by_shape(run: Run, keep: Any) -> dict[str, Floats]:
    streamed = np.arange(len(keep)) % 2 == 0
    return {JSON: run.latency[keep & ~streamed], STREAM: run.first_token[keep & streamed]}
