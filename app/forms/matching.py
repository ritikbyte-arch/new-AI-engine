"""Forgiving name matching for masters and vendor names. Never guesses between several."""

import unicodedata
from collections.abc import Callable
from difflib import SequenceMatcher

# words people put around a name ("sharma ji ka supplier"); dropped only when the full query finds nothing
FILLER = frozenset(
    ["vendor", "supplier", "suplier", "supplyer", "wala", "wale", "wali", "ji", "ka", "ke", "ki", "ko", "naam", "name", "the", "of", "वेंडर", "सप्लायर", "dawai", "dawa", "दवाई"]
)


def normalise(value: str) -> str:
    kept = [c if c.isalnum() or unicodedata.category(c).startswith("M") else " " for c in value.lower()]
    return " ".join("".join(kept).split())


def match[T](query: str, items: list[T], name: Callable[[T], str]) -> tuple[list[T], list[T]]:
    """Returns (matches, suggestions). Exact beats contains; fuzzy results are only suggestions."""
    wanted = normalise(query)
    if not wanted:
        return [], []
    named = [(item, normalise(name(item))) for item in items]
    core = " ".join(word for word in wanted.split() if word not in FILLER)
    for text in dict.fromkeys([wanted, core]):
        if not text:
            continue
        exact = [i for i, n in named if n == text]
        if exact:
            return exact, []
        partial = [i for i, n in named if text in n or (len(n) > 3 and n in text)]
        if partial:
            return partial, []
    if not core:
        return [], []
    wanted = core
    scored = sorted(
        ((SequenceMatcher(None, wanted, n).ratio(), idx, i) for idx, (i, n) in enumerate(named)), reverse=True
    )
    return [], [i for score, _, i in scored[:4] if score >= 0.7]
