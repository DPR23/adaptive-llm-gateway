"""Measures the gateway: ``python -m bench``, or ``--quick`` to see that everything still runs."""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

from bench import failover, figures, mixed, overhead, profiling, saturation, shared_state
from bench.stack import GATEWAY_CORES, GENERATOR_CORES, PINNED, ROOT, UPSTREAM_CORES
from bench.stats import LagWatch

REPORT = ROOT / "reports" / "bench"
SCENARIOS: dict[str, Callable[[int, bool, LagWatch], dict[str, Any] | None]] = {
    "overhead": overhead.run,
    "saturation": saturation.run,
    "profile": profiling.run,
    "shared_state": shared_state.run,
    "failover": failover.run,
    "mixed": mixed.run,
}


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m bench", description=__doc__)
    parser.add_argument("scenarios", nargs="*", metavar="scenario", help=", ".join(SCENARIOS))
    parser.add_argument("--repeats", type=int, default=1, help="repeats of every measurement")
    parser.add_argument("--quick", action="store_true", help="a smoke run: the numbers mean little")
    parser.add_argument("--save", action="store_true", help=f"write to {REPORT.relative_to(ROOT)}")
    args = parser.parse_args()
    if unknown := set(args.scenarios) - set(SCENARIOS):
        parser.error(f"unknown scenario {unknown.pop()!r}; choose from {', '.join(SCENARIOS)}")
    if args.save and (args.quick or args.scenarios):
        parser.error("--save needs a full run")

    if PINNED:
        # This process only waits during a run, but it must not wait on the gateway's cores.
        os.sched_setaffinity(0, UPSTREAM_CORES)
    results: dict[str, Any] = {"machine": _machine(), "repeats": args.repeats}
    for name in args.scenarios or SCENARIOS:
        print(f"== {name}", flush=True)
        lag, began = LagWatch(), time.monotonic()
        outcome = SCENARIOS[name](args.repeats, args.quick, lag)
        if outcome is None:
            continue
        results[name] = outcome | {"generator_lag": lag.summary()}
        if lag.worst_p99_ms > lag.LIMIT_MS:
            print(
                f"The generator fell behind by {lag.worst_p99_ms:.1f} ms (p99): do not trust this"
            )
        print(f"   {time.monotonic() - began:.0f} s\n", flush=True)
    if args.save:
        REPORT.mkdir(parents=True, exist_ok=True)
        (REPORT / "results.json").write_text(json.dumps(results, indent=1) + "\n")
        figures.draw(results, REPORT)
        print(f"wrote {REPORT.relative_to(ROOT)}")


def _machine() -> dict[str, Any]:
    info = Path("/proc/cpuinfo")
    models = [
        line.partition(":")[2].strip()
        for line in (info.read_text().splitlines() if info.exists() else [])
        if line.startswith("model name")
    ]
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True
    )
    return {
        "date": datetime.now(UTC).date().isoformat(),
        "commit": commit.stdout.strip() or None,
        "cpu": models[0] if models else platform.processor(),
        "cores": os.cpu_count(),
        "memory_gb": round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1),
        "kernel": platform.release(),
        "python": sys.version.split()[0],
        "packages": {
            name: version(name)
            for name in ("fastapi", "uvicorn", "uvloop", "httpx", "onnxruntime", "asyncpg", "redis")
        },
        "pinned_cores": {
            "gateway": sorted(GATEWAY_CORES),
            "upstream": sorted(UPSTREAM_CORES),
            "generator": sorted(GENERATOR_CORES),
        }
        if PINNED
        else None,
    }


if __name__ == "__main__":
    main()
