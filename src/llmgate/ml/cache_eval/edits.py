"""Small edits that change what a question asks: a danger the labelled pairs hardly contain.

They are generated, not labelled: we assume the edited question needs another answer. They mirror
the guard rules, so they show what the embedder misses, not how well the guards generalise.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable

from llmgate.cache.guards import ANTONYMS

_OPPOSITE = {
    word: opposite
    for first, second in ANTONYMS
    for pair in zip(first.split(), second.split(), strict=True)
    for word, opposite in (pair, pair[::-1])
}
_ANTONYM = re.compile(rf"\b({'|'.join(_OPPOSITE)})\b", re.IGNORECASE)
_NEGATION = re.compile(
    r"\b(can)(?:['’]t|not)\b|\b(w)on['’]t\b|n['’]t\b|\s(?:not|never)\b", re.IGNORECASE
)


def double_number(text: str) -> str:
    return re.sub(r"\d+", lambda m: str(2 * int(m[0])), text, count=1)


def drop_negation(text: str) -> str:
    def replacement(match: re.Match[str]) -> str:
        if match[2]:
            return f"{match[2]}ill"
        return match[1] or ""

    return _NEGATION.sub(replacement, text, count=1)


def swap_antonym(text: str) -> str:
    return _ANTONYM.sub(lambda m: _OPPOSITE[m[0].lower()], text, count=1)


EDITS: dict[str, Callable[[str], str]] = {
    "number doubled": double_number,
    "negation dropped": drop_negation,
    "antonym swapped": swap_antonym,
}


def edited_pairs(texts: Iterable[str], edit: Callable[[str], str]) -> list[tuple[str, str]]:
    """(original, edited) for every text the edit changes."""
    pairs = ((text, edit(text)) for text in texts)
    return [(before, after) for before, after in pairs if before != after]
