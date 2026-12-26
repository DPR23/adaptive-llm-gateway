"""The models that compete to be the router. Each maps training rows to a score for every prompt."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import lightgbm
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from llmgate.ml.router.dataset import Bools
from llmgate.ml.router.evaluate import Floats, Ints

_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_MATH = re.compile(r"[=+*/^<>∑∫√π≤≥]")
_NEGATION = re.compile(r"\b(?:not|except|never|neither|nor|least|cannot)\b", re.IGNORECASE)

FEATURE_NAMES = (
    "log_chars",
    "log_words",
    "mean_word_chars",
    "numbers_per_word",
    "math_symbols_per_word",
    "log_sentences",
    "log_lines",
    "has_negation",
    "uppercase_share",
)


def _features(text: str) -> tuple[float, ...]:
    words = text.split()
    count = max(len(words), 1)
    return (
        float(np.log1p(len(text))),
        float(np.log1p(len(words))),
        sum(map(len, words)) / count,
        len(_NUMBER.findall(text)) / count,
        len(_MATH.findall(text)) / count,
        float(np.log1p(sum(text.count(mark) for mark in ".?!"))),
        float(np.log1p(text.count("\n"))),
        float(_NEGATION.search(text) is not None),
        sum(ch.isupper() for ch in text) / max(len(text), 1),
    )


def handcrafted(texts: Sequence[str]) -> Floats:
    """One row per text, columns in FEATURE_NAMES order."""
    return np.array([_features(text) for text in texts], dtype=np.float64)


@dataclass(frozen=True)
class Inputs:
    prompts: list[str]
    embeddings: Floats
    features: Floats
    labels: Bools


# (inputs, training rows, setting) -> uncalibrated logit for every prompt
Fit = Callable[[Inputs, Ints, float], Floats]


def linear(x: Floats, labels: Bools, rows: Ints, alpha: float) -> LogisticRegression:
    return LogisticRegression(alpha=alpha, max_iter=5000).fit(x[rows], labels[rows])


def _standardised(features: Floats, rows: Ints) -> Floats:
    return np.asarray((features - features[rows].mean(axis=0)) / features[rows].std(axis=0))


def _length(inputs: Inputs, rows: Ints, alpha: float) -> Floats:
    x = _standardised(inputs.features[:, :1], rows)
    return np.asarray(linear(x, inputs.labels, rows, alpha).decision_function(x))


def _handcrafted(inputs: Inputs, rows: Ints, alpha: float) -> Floats:
    x = _standardised(inputs.features, rows)
    return np.asarray(linear(x, inputs.labels, rows, alpha).decision_function(x))


def _embeddings(inputs: Inputs, rows: Ints, alpha: float) -> Floats:
    x = inputs.embeddings
    return np.asarray(linear(x, inputs.labels, rows, alpha).decision_function(x))


def _embeddings_and_handcrafted(inputs: Inputs, rows: Ints, alpha: float) -> Floats:
    x = np.hstack([inputs.embeddings, _standardised(inputs.features, rows)])
    return np.asarray(linear(x, inputs.labels, rows, alpha).decision_function(x))


def _tfidf(inputs: Inputs, rows: Ints, alpha: float) -> Floats:
    vectorizer = TfidfVectorizer(sublinear_tf=True, min_df=2, ngram_range=(1, 2))
    # The vocabulary and document frequencies come from the training rows only.
    vectorizer.fit([inputs.prompts[i] for i in rows])
    x = vectorizer.transform(inputs.prompts)
    return np.asarray(linear(x, inputs.labels, rows, alpha).decision_function(x))


def _boosted_trees(inputs: Inputs, rows: Ints, leaves: float) -> Floats:
    x = np.hstack([inputs.embeddings, inputs.features])
    model = lightgbm.LGBMClassifier(
        num_leaves=int(leaves),
        n_estimators=300,
        learning_rate=0.03,
        min_child_samples=50,
        colsample_bytree=0.3,
        reg_lambda=5.0,
        n_jobs=2,
        random_state=0,
        deterministic=True,
        force_row_wise=True,
        verbose=-1,
    ).fit(x[rows], inputs.labels[rows])
    return np.asarray(model.booster_.predict(x, raw_score=True))


EMBEDDINGS = "embeddings + logistic regression"
# L2 strengths, strongest first; the inverse of the C values 0.03 to 3.
_ALPHAS = tuple(1 / c for c in (0.03, 0.1, 0.3, 1.0, 3.0))

# Ordered by how much the gateway would have to carry to serve it, cheapest first: model selection
# prefers the earliest entry that is not measurably worse than the best. The gateway computes the
# embedding for its cache anyway. TF-IDF needs a second tokeniser and an 80,000-term vocabulary.
CANDIDATES: dict[str, tuple[Fit, tuple[float, ...]]] = {
    "length + logistic regression": (_length, (1.0,)),
    "handcrafted + logistic regression": (_handcrafted, _ALPHAS),
    EMBEDDINGS: (_embeddings, _ALPHAS),
    "embeddings + handcrafted + logistic regression": (_embeddings_and_handcrafted, _ALPHAS),
    "TF-IDF + logistic regression": (_tfidf, _ALPHAS),
    "embeddings + handcrafted + LightGBM": (_boosted_trees, (7, 15, 31)),
}
