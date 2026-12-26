"""Splits must not leak: the claims in docs/ROUTER_EVAL.md rest on these properties."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from llmgate.ml.router.dataset import (
    BOILERPLATE_PROMPTS,
    GSM8K,
    STRONG_COLUMN,
    WEAK_COLUMN,
    assign_splits,
    load,
    related_groups,
)

PASSAGE = "in the spring of 1848 crowds filled the streets of paris and demanded a republic at once"


def words(rng: np.random.Generator, count: int) -> str:
    return " ".join(f"w{n}" for n in rng.integers(0, 10**9, size=count))


def test_prompts_sharing_a_passage_share_a_group_even_through_a_chain() -> None:
    other = "the treaty was signed by delegates of nine nations after a long winter of negotiation"
    prompts = [
        f"{PASSAGE} What happened next?",
        f"{PASSAGE} {other} Who signed?",
        f"Read this. {other} Where?",
        "What is the boiling point of water at sea level?",
    ]
    group = related_groups(prompts)
    assert group[0] == group[1] == group[2]
    assert group[3] != group[0]


def test_case_and_punctuation_do_not_hide_a_duplicate() -> None:
    group = related_groups(["What is a mutex?", "what is a MUTEX", "What is a semaphore?"])
    assert group[0] == group[1] != group[2]


def test_a_common_template_does_not_merge_unrelated_questions() -> None:
    rng = np.random.default_rng(0)
    template = "for which of these two scenarios does the main character do something clearly wrong"
    prompts = [f"{template} {words(rng, 20)}" for _ in range(BOILERPLATE_PROMPTS + 1)]
    assert len(set(related_groups(prompts))) == len(prompts)


def test_splits_keep_groups_whole_and_domains_balanced() -> None:
    rng = np.random.default_rng(1)
    domain = np.array(["law"] * 600 + ["art"] * 200)
    # Groups of up to four prompts that never cross a domain.
    group = np.concatenate([rng.integers(0, 250, 600), 1000 + rng.integers(0, 90, 200)])
    split = assign_splits(group, domain, seed=3)
    for g in np.unique(group):
        assert len(set(split[group == g])) == 1
    for name in ("law", "art"):
        here = split[domain == name]
        for part, share in (("train", 0.6), ("validation", 0.2), ("test", 0.2)):
            assert abs(np.mean(here == part) - share) < 0.03
    assert (split == assign_splits(group, domain, seed=3)).all()
    assert (split != assign_splits(group, domain, seed=4)).any()


def test_load_drops_duplicates_and_labels_only_strong_right_weak_wrong(tmp_path: Path) -> None:
    (tmp_path / "mmlu").mkdir()
    outcomes = [(True, True), (False, True), (True, False), (False, False)]
    questions = ["Name a red fruit.", "Name a tall tree.", "Name a cold sea.", "Name a loud bird."]
    rows = [
        {"prompt": text, WEAK_COLUMN: weak, STRONG_COLUMN: strong}
        for text, (weak, strong) in zip(questions, outcomes, strict=True)
    ]
    pd.DataFrame(rows).to_csv(tmp_path / "mmlu" / "mmlu_botany.csv", index=False)
    # The first question again, in a later file and with another outcome: the first one wins.
    again = pd.DataFrame([rows[0] | {WEAK_COLUMN: False}])
    again.to_csv(tmp_path / "mmlu" / "mmlu_cooking.csv", index=False)
    gsm = pd.DataFrame([{"prompt": "Two plus two?", WEAK_COLUMN: True, STRONG_COLUMN: True}])
    gsm[f"{WEAK_COLUMN}_response"] = "Four"
    gsm[f"{STRONG_COLUMN}_response"] = "It is 4."
    gsm.to_csv(tmp_path / "gsm8k_responses.csv", index=False)

    data = load(tmp_path, seed=0)
    assert data.prompts == [*questions, "Two plus two?"]
    assert data.domain.tolist() == ["botany"] * 4 + [GSM8K]
    assert data.needs_strong.tolist() == [False, True, False, False, False]
    assert data.answer_chars == (4.0, 8.0)
