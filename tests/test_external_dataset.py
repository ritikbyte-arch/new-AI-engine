"""An outside question set is used for its questions only: its answers are generic and never taught."""

import json
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest

from training import external


@pytest.fixture
def tmp_path() -> Iterator[Path]:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        yield Path(folder)


def write(path: Path, prompts: list[str]) -> None:
    rows = [{"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": p},
                          {"role": "assistant", "content": "GENERIC ANSWER depends on HIS version"}]} for p in prompts]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_questions_become_no_help_cases_and_the_outside_answer_is_never_used(tmp_path: Path) -> None:
    write(tmp_path / "train_core.jsonl", ["Explain demographic correction.", "demographic correction ka process kya hai?",
                                          "Explain demographic correction."])
    cases = external.cases(tmp_path, limit=10)

    assert len(cases) == 2  # the repeated question is kept once
    assert all(c["tool"] == "search_help" and c["scope"] == "supported" for c in cases)
    assert "GENERIC" not in json.dumps(cases)
    assert {c["lang"] for c in cases} == {"en", "hinglish"}


def test_a_question_our_own_help_answers_is_left_to_the_reviewed_help(tmp_path: Path) -> None:
    write(tmp_path / "train_core.jsonl", ["GRN kaise banate hain?"])
    assert external.cases(tmp_path, limit=10) == []


def test_the_test_file_is_kept_apart_as_a_held_out_check(tmp_path: Path) -> None:
    write(tmp_path / "train_core.jsonl", ["Explain bed transfer."])
    write(tmp_path / "test.jsonl", ["Explain bed transfer.", "How do I handle a stuck discharge summary?"])

    train = {c["turns"][0] for c in external.cases(tmp_path, limit=10)}
    held = {c["turns"][0] for c in external.held_out(tmp_path)}

    assert held == {"How do I handle a stuck discharge summary?"}  # a question seen in training is not a fair test
    assert train.isdisjoint(held)


def test_the_limit_is_kept_and_the_choice_is_repeatable(tmp_path: Path) -> None:
    write(tmp_path / "train_core.jsonl", [f"Explain zorblax quuxification {n} please." for n in range(50)])
    first, second = external.cases(tmp_path, limit=7), external.cases(tmp_path, limit=7)
    assert len(first) == 7 and first == second


def test_standards_and_demo_catalog_questions_are_left_out(tmp_path: Path) -> None:
    """FHIR profile and Bahmni demo-catalogue questions are about other products, not how staff use this software."""
    write(tmp_path / "train_core.jsonl", [
        "In the NRCeS ABDM/NHCX FHIR IG v6.5.0 Claim profile, what cardinality applies to Claim.item?",
        'How is "Elbow - Right, 2 views (X-ray)" categorized in the Bahmni demo other-investigations catalog (row 19)?',
        "Explain zorblax quuxification please.",
    ])
    write(tmp_path / "test.jsonl", ["In the NRCeS ABDM/NHCX FHIR IG v6.5.0 Task profile, which type applies to Task.input?"])

    assert [c["turns"][0] for c in external.cases(tmp_path, limit=10)] == ["Explain zorblax quuxification please."]
    assert external.held_out(tmp_path) == []


def test_version_tagged_standards_questions_are_left_out(tmp_path: Path) -> None:
    write(tmp_path / "train_core.jsonl", ["ABDM v6.5.0 DischargeSummaryRecord: does Composition.status have mustSupport?"])
    assert external.cases(tmp_path, limit=10) == []
