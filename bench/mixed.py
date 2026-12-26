"""An invented workload from end to end: what the cache and the router save together.

The savings depend on how often questions repeat, which is an assumption here, not a finding.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from bench.questions import REWORDINGS, routing_data
from bench.stack import Run, gateway, gateway_config, load, poisson, upstream
from bench.stats import LagWatch, show, spread, table
from bench.upstream import fingerprint

RATE, SECONDS = 30, 30
VERBATIM, REWORDED = 0.15, 0.15
ANSWER_TOKENS = 100
WEAK_MODELS = ("small-1", "small-2")


def workload(rng: np.random.Generator, count: int) -> tuple[list[str], list[int]]:
    """The texts to send, and for each the row of the question it stands for.

    Questions come from the router's test split, so it has not seen them. A repeat picks any earlier
    question with equal probability; half of the repeats are padded with a polite phrase.
    """
    data = routing_data()
    fresh = iter(rng.permutation(data.rows("test")))
    texts, rows = [], []
    for _ in range(count):
        kind = rng.random()
        if not rows or kind >= VERBATIM + REWORDED:
            row = int(next(fresh))
            text = data.prompts[row]
        else:
            row = rows[rng.integers(len(rows))]
            text = data.prompts[row]
            if kind >= VERBATIM:
                text = REWORDINGS[rng.integers(len(REWORDINGS))].format(text)
        texts.append(text)
        rows.append(row)
    return texts, rows


def run(repeats: int, quick: bool, lag: LagWatch) -> dict[str, Any]:
    results = []
    for repeat in range(repeats):
        with upstream() as up, gateway(gateway_config(up)) as gw:
            up.set(tokens=ANSWER_TOKENS)
            arrivals = poisson(RATE, 5 if quick else SECONDS, seed=repeat)
            texts, rows = workload(np.random.default_rng(repeat), len(arrivals))
            streams = [i % 2 == 0 for i in range(len(texts))]
            outcome = lag(load(gw.port, arrivals, texts, streams=streams))
            cost = gw.metric("llmgate_cost_usd_total")
            baseline = gw.metric("llmgate_baseline_cost_usd_total")
            uncached = gw.metric("llmgate_baseline_cost_usd_total", cache="miss")
        results.append(
            _shares(outcome, texts, rows)
            | {
                "cost_vs_always_strong_pct": cost / baseline * 100,
                "cost_with_cache_only_pct": uncached / baseline * 100,
                "cost_with_router_only_pct": cost / uncached * 100,
            }
        )
    summary = spread(results)
    print(
        f"Invented workload: {VERBATIM:.0%} of the requests repeat an earlier question word for\n"
        f"word, {REWORDED:.0%} repeat one with a polite phrase added, the rest are new"
    )
    table(["measure", "value"], [[name, show(cell)] for name, cell in summary.items()])
    return {
        "summary": summary,
        "workload": {
            "requests_per_repeat": RATE * SECONDS,
            "rate_per_s": RATE,
            "verbatim_share": VERBATIM,
            "reworded_share": REWORDED,
            "answer_tokens": ANSWER_TOKENS,
        },
    }


def _shares(run: Run, texts: list[str], rows: list[int]) -> dict[str, float | None]:
    data = routing_data()
    assert run.ok.all()
    question_of = {fingerprint(text): row for text, row in zip(texts, rows, strict=True)}
    asked = np.array(rows)
    answered = np.array([question_of[found] for found in run.answer])
    exact, semantic = run.cache == "exact", run.cache == "semantic"
    miss = run.cache == "miss"
    weak = np.isin(run.model, WEAK_MODELS)
    # Whether the two models got this question right is known from RouteLLM's published outcomes.
    # An answer to another question counts as wrong.
    correct = np.where(weak, data.weak_correct[asked], data.strong_correct[asked])
    correct &= answered == asked
    return {
        "exact_hits_pct": float(exact.mean()) * 100,
        "semantic_hits_pct": float(semantic.mean()) * 100,
        "semantic_hits_for_another_question": float((semantic & (answered != asked)).sum()),
        "misses_sent_to_weak_pct": float(weak[miss].mean()) * 100,
        "accuracy_pct": float(correct.mean()) * 100,
        "accuracy_always_strong_pct": float(data.strong_correct[asked].mean()) * 100,
        "accuracy_always_weak_pct": float(data.weak_correct[asked].mean()) * 100,
        "exact_hit_p50_ms": _p(run, exact, 50),
        "exact_hit_p95_ms": _p(run, exact, 95),
        "miss_p50_ms": _p(run, miss, 50),
    }


def _p(run: Run, keep: Any, q: int) -> float | None:
    return float(np.percentile(run.latency[keep], q)) * 1000 if keep.any() else None
