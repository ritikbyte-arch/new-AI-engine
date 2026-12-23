"""v4.1 training examples: the faults v4 showed on the held-out set (refusals, undo, permissions, short follow-ups)."""

from typing import Any

from training import flows_v41
from training.seeds import PATIENT_DATASETS, names_approval

ALL = flows_v41.cases()


def kind(name: str) -> list[dict[str, Any]]:
    return [c for c in ALL if c["kind"] == name]


def test_every_group_is_taught_in_english_hinglish_and_hindi() -> None:
    for name in {c["kind"] for c in ALL}:
        assert {c["lang"] for c in kind(name)} == {"en", "hinglish", "hi"}, name


def test_a_patient_list_that_is_not_approved_is_refused_in_words_with_the_real_reason() -> None:
    cases = kind("patoff")
    assert len(cases) >= 150
    for case in cases:
        reply = case["steps"][0][0]
        assert names_approval(reply), (case["id"], reply)  # the hospital has not approved it, not "no permission"
        assert case["explain"] and case["absent"] == ["table"]
        assert not any(f"{d}.read" in case["caps"] for d in PATIENT_DATASETS), case["id"]


def test_a_refusal_never_calls_decline_or_a_report_for_a_patient_list() -> None:
    for case in kind("patoff"):
        assert case["steps"] == [[case["steps"][0][0]]]  # words only


def test_undo_with_nothing_open_calls_cancel_task() -> None:
    cases = kind("undo")
    assert len(cases) >= 40
    for case in cases:
        assert case["steps"][0][0] == [("cancel_task", {})]


def test_a_change_the_user_may_not_make_is_declined_for_permission_not_called_not_integrated() -> None:
    cases = kind("noperm")
    assert len(cases) >= 40
    for case in cases:
        (name, args), = case["steps"][0][0]
        assert name == "decline" and args["kind"] == "no_permission" and args["language"] == case["lang"]
        assert case["scope"] == "no_permission"
        assert not any(c.endswith(".update") and c.split(".")[0] in case["id"] for c in case["caps"]), case["id"]


def test_a_short_value_in_an_open_form_fills_it_and_never_changes_a_saved_record() -> None:
    cases = kind("fillnext")
    assert len(cases) >= 60
    for case in cases:
        second = case["steps"][1][0]
        assert [name for name, _ in second] == ["set_fields"], case["id"]
        assert len(case["turns"][1].split()) <= 4, case["turns"][1]  # the scope keeps the open form's tools for short words
