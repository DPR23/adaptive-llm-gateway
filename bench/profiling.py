"""Where the event loop spends its CPU time, by component, from cProfile."""

from __future__ import annotations

import pstats
import re
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

from bench.questions import Questions, cycle
from bench.saturation import EXACT, NO_EMBEDDING, PLAIN_MISS
from bench.stack import gateway, gateway_config, load, poisson, upstream
from bench.stats import LagWatch, table

# A function belongs to the first group whose pattern its path matches.
GROUPS = {
    "HTTP client to the upstream (httpx, httpcore, h11)": r"/(httpx|httpcore|h11|sniffio|anyio)/",
    "llmgate, reading the upstream's stream": r"llmgate/providers/",
    "llmgate, the rest": r"/src/llmgate/",
    "web framework (FastAPI, Starlette, uvicorn)": r"/(fastapi|starlette|uvicorn)/",
    "JSON and validation (json, pydantic)": r"/(json|pydantic)/",
    "logging": r"/logging/",
    "metrics (prometheus_client)": r"/prometheus_client/",
    "asyncio and contextlib": r"/asyncio/|contextlib",
}


def run(repeats: int, quick: bool, lag: LagWatch) -> dict[str, Any]:
    """One run each: a profile is for ranking costs, not for measuring them."""
    seconds = 2 if quick else 5
    result = {}
    with upstream() as up, tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "gateway.prof"
        for name, rate in ((PLAIN_MISS, 40), (EXACT, 300)):
            arrivals = poisson(rate, seconds, seed=5)
            asked = Questions(5).take(40 if name == EXACT else len(arrivals))
            own = {}
            # What a run without the load costs too, such as imports, is subtracted.
            for loaded in (False, True):
                with gateway(gateway_config(up, **NO_EMBEDDING), profile=path) as gw:
                    if name == EXACT:
                        load(gw.port, [i / 20 for i in range(len(asked))], asked)
                    if loaded:
                        lag(load(gw.port, arrivals, cycle(asked, len(arrivals))))
                own[loaded] = _own_seconds(path)
            serving = own[True] - own[False]
            result[name] = {
                group: round(own_s / serving.total() * 100, 1)
                for group, own_s in serving.most_common()
            }
    for name, shares in result.items():
        print(f"Event loop, share of the time that cProfile sees, {name}")
        table(["component", "share %"], [[g, f"{share:.0f}"] for g, share in shares.items()])
    return result


def _own_seconds(path: Path) -> Counter[str]:
    """By group. Time spent in C code is charged to the Python code that called it."""
    seconds: Counter[str] = Counter()
    stats = pstats.Stats(str(path)).stats  # type: ignore[attr-defined]
    for (file, _, name), (_, _, own, _, callers) in stats.items():
        if file == "~":
            for caller, (_, _, own_from_caller, _) in callers.items():
                seconds[_group(caller[0])] += own_from_caller
        elif not (file.endswith("asyncio/runners.py") and name == "run"):
            # cProfile cannot see into uvloop: its time, waiting included, is charged here.
            seconds[_group(file)] += own
    return seconds


def _group(file: str) -> str:
    return next((name for name, pattern in GROUPS.items() if re.search(pattern, file)), "other")
