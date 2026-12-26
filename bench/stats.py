"""Percentiles, and how much they vary between repeats."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from bench.stack import Floats, Run

PERCENTILES = {"p50": 50, "p95": 95, "p99": 99}


def percentiles_ms(repeats: Sequence[Floats], minus: Sequence[Floats] = ()) -> dict[str, Any]:
    """Percentiles of all repeats taken together, with the lowest and the highest single repeat.

    ``minus`` is subtracted percentile by percentile. For p95 and p99 that is not the percentile of
    the difference, but it comes close when ``minus`` barely varies, as with the mock upstream.
    """
    summary = {}
    for name, q in PERCENTILES.items():

        def value(times: Sequence[Floats], q: int = q) -> float:
            return float(np.percentile(np.concatenate(times), q)) * 1000

        base = value(minus) if minus else 0.0
        singles = [value([one]) for one in repeats]
        bases = [value([one]) for one in minus] or [0.0] * len(singles)
        changes = [one - other for one, other in zip(singles, bases, strict=True)]
        summary[name] = _cell(value(repeats) - base, changes)
    return summary | {"samples": sum(map(len, repeats))}


def spread(repeats: Sequence[Mapping[str, float | None]]) -> dict[str, dict[str, Any]]:
    """The median over the repeats, with the lowest and the highest, for every measure."""
    summary = {}
    for name in repeats[0]:
        values = [value for one in repeats if (value := one[name]) is not None]
        summary[name] = _cell(float(np.median(values)) if values else None, values)
    return summary


def _cell(value: float | None, repeats: Sequence[float]) -> dict[str, Any]:
    rounded = [round(one, 4) for one in repeats]
    return {
        "value": None if value is None else round(value, 4),
        "min": min(rounded, default=None),
        "max": max(rounded, default=None),
        "repeats": len(rounded),
    }


def show(cell: Mapping[str, Any], digits: int = 1) -> str:
    """``value (lowest to highest)``, or a dash where it never happened."""
    if cell["value"] is None:
        return "-"
    low, value, high = (f"{cell[key]:.{digits}f}" for key in ("min", "value", "max"))
    return f"{value} ({low} to {high})" if cell["repeats"] > 1 else value


def table(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> None:
    cells = [[str(cell) for cell in row] for row in (headers, *rows)]
    widths = [max(len(row[i]) for row in cells) for i in range(len(headers))]
    for row in cells:
        print("  " + "  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)))
    print(flush=True)


class LagWatch:
    """Checks that the generator kept its schedule. If it did not, it was the bottleneck."""

    LIMIT_MS = 1.0

    def __init__(self) -> None:
        self.worst_p99_ms = 0.0
        self.max_ms = 0.0
        self.runs = 0

    def __call__(self, run: Run) -> Run:
        self.runs += 1
        self.worst_p99_ms = max(self.worst_p99_ms, float(np.percentile(run.lag, 99)) * 1000)
        self.max_ms = max(self.max_ms, float(run.lag.max()) * 1000)
        return run

    def summary(self) -> dict[str, Any]:
        return {
            "runs": self.runs,
            "worst_p99_ms": round(self.worst_p99_ms, 3),
            "max_ms": round(self.max_ms, 3),
            "generator_was_the_bottleneck": self.worst_p99_ms > self.LIMIT_MS,
        }
