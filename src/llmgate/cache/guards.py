"""Cheap lexical checks that veto a semantic cache hit when the two questions clearly differ.

Embeddings put "5 mg" next to "50 mg" and "safe" next to "not safe", so no similarity threshold can
tell them apart. docs/CACHE_EVAL.md measures what these rules catch and what they cost.
"""

from __future__ import annotations

import re
from collections import Counter

_NUMBER = re.compile(
    # A minus counts only at the start of a word: not in "covid-19" or "5-10".
    r"((?:(?<!\S)-)?(?:\d{1,3}(?:,\d{3})+(?!\d)|\d+)(?:\.\d+)*)"
    r"(?:\s?(%|[a-z]+))?"
)
_WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")
_LITERAL = re.compile(r"`([^`]+)`|\"([^\"]+)\"|“([^“”]+)”")

_NUMBER_WORDS = {
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
}

_UNITS = {
    alias: aliases[0]
    for aliases in (
        ("mcg", "microgram", "micrograms", "ug"),
        ("mg", "milligram", "milligrams"),
        ("g", "gram", "grams"),
        ("kg", "kgs", "kilogram", "kilograms", "kilo", "kilos"),
        ("lb", "lbs", "pound", "pounds"),
        ("oz", "ounce", "ounces"),
        ("ml", "milliliter", "milliliters", "millilitre", "millilitres"),
        ("l", "liter", "liters", "litre", "litres"),
        ("mm", "millimeter", "millimeters", "millimetre", "millimetres"),
        ("cm", "centimeter", "centimeters", "centimetre", "centimetres"),
        ("m", "meter", "meters", "metre", "metres"),
        ("km", "kilometer", "kilometers", "kilometre", "kilometres"),
        ("mile", "miles"),
        ("second", "seconds", "sec", "secs"),
        ("minute", "minutes", "min", "mins"),
        ("hour", "hours", "hr", "hrs"),
        ("day", "days"),
        ("week", "weeks", "wk", "wks"),
        ("month", "months"),
        ("year", "years", "yr", "yrs"),
        ("kb",),
        ("mb",),
        ("gb",),
        ("tb",),
        ("%", "percent"),
    )
    for alias in aliases
}

_NEGATIONS = frozenset({"not", "no", "never", "without", "cannot", "cant", "dont", "wont", "isnt"})

# Words in the same position are opposites. Any form of one side vetoes any form of the other.
# The positions matter to ml/cache_eval/edits.py, so "lower" is listed for both raise and higher.
ANTONYMS = (
    ("increase increases increased increasing", "decrease decreases decreased decreasing"),
    # "lower" is not opposed to "high": "lower my blood pressure" is what "high" pressure needs.
    ("raise higher raises raised raising", "lower lower lowers lowered lowering"),
    ("high", "low"),
    ("gain gains gained gaining", "lose loses lost losing"),
    ("start starts started starting", "stop stops stopped stopping"),
    ("enable enables enabled enabling", "disable disables disabled disabling"),
    ("install installs installed installing", "uninstall uninstalls uninstalled uninstalling"),
    ("encrypt encrypts encrypted encrypting", "decrypt decrypts decrypted decrypting"),
    ("encode encodes encoded encoding", "decode decodes decoded decoding"),
    ("import imports imported importing", "export exports exported exporting"),
    ("buy buys buying bought", "sell sells selling sold"),
    ("before", "after"),
    ("maximum max", "minimum min"),
    ("most", "least"),
    ("best", "worst"),
    ("ascending", "descending"),
    ("left", "right"),
    ("male man men boy", "female woman women girl"),
)
# word -> (pair index, side)
_SIDES = {
    word: (index, side)
    for index, pair in enumerate(ANTONYMS)
    for side, forms in enumerate(pair)
    for word in forms.split()
}


def _numbers(text: str, words: list[str]) -> tuple[Counter[str], dict[str, str]]:
    counts: Counter[str] = Counter()
    units: dict[str, str] = {}
    for raw, unit in _NUMBER.findall(text):
        value = raw.replace(",", "")
        counts[value] += 1
        if unit in _UNITS:
            units[value] = _UNITS[unit]
    counts.update(_NUMBER_WORDS[word] for word in words if word in _NUMBER_WORDS)
    return counts, units


def _overlap(a: list[str], b: list[str]) -> float:
    """Jaccard similarity of the two word sets, ignoring negations."""
    set_a, set_b = ({w for w in words if not _negates(w)} for words in (a, b))
    return len(set_a & set_b) / max(1, len(set_a | set_b))


def _negates(word: str) -> bool:
    return word in _NEGATIONS or word.endswith("n't")


def _antonyms_swapped(a: list[str], b: list[str]) -> bool:
    sides_a = {_SIDES[word] for word in a if word in _SIDES}
    sides_b = {_SIDES[word] for word in b if word in _SIDES}
    return any(
        (pair, 1 - side) in sides_b
        and (pair, side) not in sides_b
        and (pair, 1 - side) not in sides_a
        for pair, side in sides_a
    )


def conflicts(query: str, cached: str, *, min_overlap: float = 0.5) -> str | None:
    """Why ``cached``'s answer must not be served for ``query``, or None if no rule objects.

    People add or drop a "not" or an age when they rephrase a question from scratch. In a near copy
    the same change is the whole point, so those two rules need ``min_overlap`` shared words.
    """
    a, b = (text.lower().replace("’", "'") for text in (query, cached))
    words_a, words_b = _WORD.findall(a), _WORD.findall(b)

    numbers_a, units_a = _numbers(a, words_a)
    numbers_b, units_b = _numbers(b, words_b)
    only_a, only_b = numbers_a - numbers_b, numbers_b - numbers_a
    # "one" is usually a pronoun ("which one"), so it may match a 1 but never demands one.
    if "one" in words_b:
        only_a.pop("1", None)
    if "one" in words_a:
        only_b.pop("1", None)
    if only_a and only_b:
        return "numbers"
    if any(units_b.get(value, unit) != unit for value, unit in units_a.items()):
        return "units"
    if _antonyms_swapped(words_a, words_b):
        return "antonyms"
    literals_a, literals_b = ({"".join(m) for m in _LITERAL.findall(t)} for t in (query, cached))
    if literals_a and literals_b and literals_a != literals_b:
        return "literals"

    negation_flipped = any(map(_negates, words_a)) != any(map(_negates, words_b))
    if (only_a or only_b or negation_flipped) and _overlap(words_a, words_b) >= min_overlap:
        return "negation" if negation_flipped else "numbers"
    return None
