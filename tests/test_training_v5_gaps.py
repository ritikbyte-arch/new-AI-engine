"""The second v5 part: help answers come from the reviewed article, and "iska" is never a name."""

import re

from app.knowledge.search import search
from training import flows_v5_gaps
from training.flows_v5_gaps import HELP

ALL = flows_v5_gaps.cases()


def test_every_help_question_finds_the_article_its_answer_was_written_from() -> None:
    missed = [query for source, query, _, _ in HELP if f"{source}.md" not in [s.source for s in search(query)]]
    assert not missed


def test_a_help_answer_uses_only_button_and_field_names_the_article_has() -> None:
    """A name in capitals inside the sentence is something the user will look for on the screen."""
    bad = []
    for source, query, _, replies in HELP:
        page = " ".join(f"{s.source[:-3].replace('_', ' ')} {s.title} {s.body}" for s in search(query)).lower()
        for name in re.findall(r"(?<=[a-z,;:] )[A-Z][A-Za-z/]+(?: [A-Z&][A-Za-z/]*)*", replies["en"]):
            words = [w for w in re.findall(r"[A-Za-z]+", name.lower()) if w not in ("i", "by")]
            if not all(w in page for w in words):
                bad.append((source, name))
    assert not bad


def test_a_pointing_word_is_never_sent_as_a_name() -> None:
    pointing = [c for c in ALL if c["kind"] == "pointing"]
    assert len(pointing) > 100
    for case in pointing:
        name, args = case["steps"][1][0][0]
        assert args[name.removeprefix("change_")] == ""


def test_every_group_is_in_three_languages_and_no_two_cases_are_the_same() -> None:
    for kind in {c["kind"] for c in ALL}:
        assert {c["lang"] for c in ALL if c["kind"] == kind} == {"en", "hinglish", "hi"}, kind
    said = [tuple(t.lower() for t in c["turns"]) for c in ALL]
    assert len(said) == len(set(said))
