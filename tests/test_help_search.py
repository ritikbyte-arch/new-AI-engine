"""The right help page must be among the three the model is given. Half the questions were never used for tuning."""

import json
from pathlib import Path

import pytest

from app.knowledge.search import search, sections

QUESTIONS = json.loads((Path(__file__).parents[1] / "evals/help_questions.json").read_text(encoding="utf-8"))


def found(rows: list[dict[str, str]]) -> float:
    return sum(any(s.source == r["source"] for s in search(r["q"])) for r in rows) / len(rows)


@pytest.mark.parametrize("half", [0, 1], ids=["tuned", "held-out"])
def test_the_right_page_is_found(half: int) -> None:
    assert found(QUESTIONS[half::2]) >= 0.9


def test_a_question_about_nothing_here_finds_nothing() -> None:
    assert search("cricket match score") == []


def test_every_help_page_can_be_found() -> None:
    pages = {p.name for p in (Path(__file__).parents[1] / "knowledge").glob("*.md")}
    assert {s.source for s in sections()} == pages


def test_the_source_shown_is_the_screen_asked_about() -> None:
    for wording in ("GRN kaise banate hain?", "how to create GRN goods received note", "goods receipt note create"):
        assert search(wording)[0].source == "stock_receiving.md"
    first = sum(search(r["q"])[0].source == r["source"] for r in QUESTIONS if search(r["q"]))
    assert first / len(QUESTIONS) >= 0.85
