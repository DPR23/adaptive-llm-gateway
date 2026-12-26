import pytest

from llmgate.cache.guards import ANTONYMS, conflicts

CONFLICTS = [
    ("Is 5 mg safe?", "Is 50 mg safe?", "numbers"),
    ("Convert 1,000 to binary", "Convert 100 to binary", "numbers"),
    ("Is -5 C too cold?", "Is 5 C too cold?", "numbers"),
    ("What changed in Python 3.1?", "What changed in Python 3.10?", "numbers"),
    ("Can I take three pills?", "Can I take two pills?", "numbers"),
    ("Does vitamin B12 help?", "Does vitamin B6 help?", "numbers"),
    # Different numbers on both sides conflict however differently the rest is worded.
    ("My son is 5, how much syrup?", "Paracetamol dose for a child aged 11", "numbers"),
    # A number on one side only matters when the rest is nearly the same.
    ("How do I update Windows?", "How do I update Windows 11?", "numbers"),
    ("Is 5 mg safe?", "Is 5 g safe?", "units"),
    ("Is a 5% rise normal?", "Is a 5 kg rise normal?", "units"),
    ("Is it safe to eat?", "Is it not safe to eat?", "negation"),
    ("Can I drink coffee now?", "Can't I drink coffee now?", "negation"),
    ("Why doesn’t the build work?", "Why does the build work?", "negation"),
    ("How do I increase my heart rate?", "How do I decrease my heart rate?", "antonyms"),
    ("Take it before meals?", "Take it after meals?", "antonyms"),
    ("What does `git reset` do?", "What does `git revert` do?", "literals"),
    ('Translate "good night" to French', 'Translate "good day" to French', "literals"),
]

SAFE = [
    ("Can I take 2 pills?", "Can I take two pills?"),
    ("Can I take 1 pill?", "Can I take one pill?"),
    ("Which is better?", "Which one is better?"),
    ("Is 5 or 10 mg better?", "Is 10 or 5 mg better?"),
    ("Walk 10,000 steps?", "Walk 10000 steps?"),
    ("Is 5mg safe?", "Is 5 milligrams safe?"),
    ("Is COVID-19 seasonal?", "Is covid 19 seasonal?"),
    ("Is 5-10 mg fine?", "Is 5 to 10 mg fine?"),
    ("I am 39, am I overweight?", "Does my weight suit my age of 39 years?"),
    ("Why can't I sleep?", "Why can’t I sleep?"),
    ("Is it not safe?", "Isn't it safe?"),
    # Rephrased from scratch: the extra negation or number is wording, not a changed question.
    ("I can't fall asleep at night, any tips?", "What helps with insomnia?"),
    ("How should a 40 year old start running?", "Beginner jogging plan for adults"),
    ("How do I lower my blood pressure?", "What helps against high blood pressure?"),
    # Both sides mention both directions.
    ("Go from low to high", "Go from high to low"),
    ("What does `ls` do?", "What does the ls command do?"),
    ("", ""),
]


@pytest.mark.parametrize(("query", "cached", "reason"), CONFLICTS)
def test_vetoes_changed_question_in_both_directions(query: str, cached: str, reason: str) -> None:
    assert conflicts(query, cached) == reason
    assert conflicts(cached, query) == reason


@pytest.mark.parametrize(("query", "cached"), SAFE)
def test_allows_same_question_in_both_directions(query: str, cached: str) -> None:
    assert conflicts(query, cached) is None
    assert conflicts(cached, query) is None


def test_min_overlap_decides_whether_a_flipped_negation_counts() -> None:
    # Shared words apart from the negation: {i, eat, eggs} out of {can, i, eat, eggs, raw}.
    pair = ("Can I eat eggs?", "Can't I eat raw eggs?")
    assert conflicts(*pair, min_overlap=0.6) == "negation"
    assert conflicts(*pair, min_overlap=0.61) is None


def test_antonym_table_is_consistent() -> None:
    sides = [set(side.split()) for pair in ANTONYMS for side in pair]
    assert sum(len(side) for side in sides) == len(set().union(*sides)), "a word is on two sides"
    assert all(len(first.split()) == len(second.split()) for first, second in ANTONYMS)
