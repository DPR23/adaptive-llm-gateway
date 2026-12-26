"""Train, evaluate and export the router. Rebuilds artifacts/router and reports/router.

Needs scripts/download_routing_data.py and scripts/download_model.py to have run. The first run
embeds about 18,000 texts, which takes several minutes on a CPU; later runs use data/cache/.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from llmgate.config import load_config
from llmgate.ml.router import dataset, figures
from llmgate.ml.router.candidates import EMBEDDINGS
from llmgate.ml.router.holdout import cost_quality_series, evaluate_on_test, scoring_latency
from llmgate.ml.router.train import (
    Experiment,
    cached_embeddings,
    compare_candidates,
    fit_router,
    learning_curve,
)

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "cache" / "router"
ARTIFACT = ROOT / "artifacts" / "router"
REPORT = ROOT / "reports" / "router"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    seed = parser.parse_args().seed

    data = dataset.load(ROOT / "data" / "raw" / "routellm", seed=seed)
    experiment = Experiment(data, cached_embeddings(data.prompts, CACHE), seed)
    models = load_config(ROOT / "config" / "demo.yaml").models
    prices = (models["small-1"], models["large-1"])

    candidates, chosen, setting = compare_candidates(experiment)
    print(f"chosen on validation: {chosen} (alpha={setting:g})")
    if chosen != EMBEDDINGS:
        raise SystemExit("RouterModel can only serve the embeddings model; extend it first")
    model, validation = fit_router(experiment, data.rows("train"), data.rows("validation"), setting)
    learning = learning_curve(experiment, setting)

    # Nothing above this line has read the test split, and nothing below it changes the model.
    test = evaluate_on_test(experiment, model, setting, prices, CACHE)

    model.save(
        ARTIFACT,
        provenance={
            "predicts": "strong model right and weak model wrong",
            "weak_model": dataset.WEAK_COLUMN,
            "strong_model": dataset.STRONG_COLUMN,
            "data": "https://github.com/lm-sys/RouteLLM evaluation outcomes (Apache-2.0)",
            "l2_alpha": setting,
            "training_rows": len(data.rows("train")),
            "seed": seed,
        },
    )
    REPORT.mkdir(parents=True, exist_ok=True)
    metrics = {
        "seed": seed,
        "rows": {split: len(data.rows(split)) for split in dataset.SPLITS},
        "related_groups": len(np.unique(data.group)),
        "candidates_on_validation": candidates,
        "chosen": chosen,
        "validation": validation,
        "learning_curve_on_validation": learning,
        "test": test,
        "prices_usd_per_mtok": {
            tier: [price.input_usd_per_mtok, price.output_usd_per_mtok]
            for tier, price in zip(("weak", "strong"), prices, strict=True)
        },
        # The only entry that differs between two runs.
        "scoring_latency": scoring_latency(model, experiment.embeddings[0]),
    }
    (REPORT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    figures.cost_quality(
        REPORT / "cost_quality.png",
        cost_quality_series(experiment, model, prices),
        test["subsets"]["all"]["strong_share"],
    )
    figures.calibration(REPORT / "calibration.png", test["calibration_bins"])
    figures.learning_curve(REPORT / "learning_curve.png", learning)
    print(json.dumps(test["subsets"]["all"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
