"""Training examples for the Item Master tools: written calls must be valid, safe and pass the real assistant."""

import json
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from app.agents import action_agent
from app.agents.report_agent import Filter
from app.persistence.audit import Audit
from training import build_flows, flows, flows_item
from training.export import held_out
from training.generate import CAPS
from training.seeds import golden

NAMES = flows_item.ITEM_NAMES
TYPES = {"name", "nameless", "hsn", "detail", "medicine", "code", "lookups", "followup", "denied", "open", "report", "list", "ask"}


def item_cases() -> list[dict[str, Any]]:
    return flows_item.cases()


def calls(case: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    # a step is [the calls, the reply]; a turn answered in words alone is [the reply]
    return [(name, args) for turn in case["steps"] if turn and not isinstance(turn[0], str) for name, args in turn[0]]


def test_every_kind_of_request_has_all_three_languages() -> None:
    seen = {(c["kind"], c["lang"]) for c in item_cases()}
    for kind in TYPES:
        assert {lang for k, lang in seen if k == kind} == {"en", "hinglish", "hi"}, kind


def test_there_are_enough_examples_and_enough_held_out_to_measure_them() -> None:
    cases = item_cases()
    assert len(cases) >= 200
    ids = {c["id"] for c in cases}
    assert len(ids) >= 100  # a held-out split is per id, so each id is one question and its rewrites
    side = Counter(held_out(i) for i in ids)
    assert side[True] >= 8 and side[False] >= 60


def test_every_written_call_matches_the_tool_schema() -> None:
    fields = set(action_agent.FIELDS["item"].model_fields)
    anywhere = set(action_agent.ANY_FIELDS.model_fields)
    for case in item_cases():
        assert len(case["steps"]) == len(case["turns"])
        for name, args in calls(case):
            if name == "new_item":
                assert set(args) <= fields, (case["id"], set(args) - fields)
                action_agent.FIELDS["item"].model_validate(args)  # Yes/No and Active/Inactive are fixed lists
            elif name == "set_fields":
                assert set(args) <= anywhere, (case["id"], set(args) - anywhere)
                action_agent.ANY_FIELDS.model_validate(args)
            elif name == "run_report":
                assert args["dataset"] in ("itemStock", "lowStock")
                for f in args.get("filters", []):
                    Filter.model_validate(f)
            elif name == "decline":
                assert args["kind"] in ("no_permission", "off_topic", "clinical", "not_in_software")
                assert args["language"] == case["lang"]
            else:
                assert name == "open_item_screen" and args == {}, (case["id"], name)


def test_only_a_request_to_add_an_item_calls_new_item() -> None:
    for case in item_cases():
        used = {name for name, _ in calls(case)}
        if case["kind"] in ("report", "list", "ask", "open", "denied"):
            assert "new_item" not in used and "set_fields" not in used, case["id"]
        else:
            assert "new_item" in used, case["id"]


def test_the_name_is_never_sent_as_the_item_code() -> None:
    for case in item_cases():
        for name, args in calls(case):
            if name == "new_item" and "code" in args:
                assert case["kind"] == "code" and args["code"] != args.get("name"), case["id"]
            if name == "new_item" and args.get("name"):
                assert args["name"] in " ".join(case["turns"]), case["id"]  # exactly what the user wrote


def test_strength_is_its_own_field_only_when_the_user_names_it() -> None:
    for case in item_cases():
        for name, args in calls(case):
            if name == "new_item" and "strength" in args:
                said = " ".join(case["turns"]).lower()
                assert any(w in said for w in ("strength", "strenth", "taqat", "ताकत", "potency")), case["id"]


def test_a_user_without_the_right_is_refused_with_no_permission_and_not_not_integrated() -> None:
    denied = [c for c in item_cases() if c["kind"] == "denied"]
    assert len(denied) >= 12
    for case in denied:
        assert case["scope"] == "no_permission" and case["tool"] == "decline", case["id"]
        assert calls(case) == [("decline", {"kind": "no_permission", "language": case["lang"]})]
        assert "item.create" not in case["caps"], case["id"]


def test_opening_the_screen_is_an_open_call_and_never_a_report() -> None:
    opens = [c for c in item_cases() if c["kind"] == "open"]
    assert len(opens) >= 12
    for case in opens:
        assert calls(case) == [("open_item_screen", {})] and case["navigate"] is True, case["id"]


def test_questions_about_stock_or_lists_are_not_taught_as_adding() -> None:
    for case in item_cases():
        if case["kind"] == "report":
            assert case["tool"] == "run_report"
        if case["kind"] == "ask":  # no item named: ask which one, do not guess and do not report
            assert calls(case) == [] and case["reply_has"], case["id"]


def test_no_example_repeats_a_golden_question_so_the_golden_cases_stay_a_fair_test() -> None:
    taken = {t.strip().lower() for g in golden() for t in g["turns"]}
    for case in item_cases():
        assert case["turns"][-1].strip().lower() not in taken, case["turns"]


def test_the_examples_use_made_up_names_only() -> None:
    assert len(NAMES) >= 12 and len(set(NAMES)) == len(NAMES)
    text = json.dumps(item_cases(), ensure_ascii=False)
    for forbidden in ("@", "http", "GSTIN", "UHID"):
        assert forbidden not in text


def test_the_item_cases_are_part_of_the_everyday_flows() -> None:
    ids = {c["id"] for c in flows.cases()}
    assert {c["id"] for c in item_cases()} <= ids
    assert all(c["id"].startswith("flow-item-") for c in item_cases())


def test_the_new_files_use_lf_line_endings() -> None:
    root = Path(__file__).resolve().parent.parent
    for path in ("training/flows_item.py", "tests/test_training_item_flows.py"):
        assert b"\r\n" not in (root / path).read_bytes(), path


def test_the_item_rights_are_in_the_training_user() -> None:
    assert {"item.read", "item.create", "item.update"} <= set(CAPS)


@pytest.fixture
async def audit() -> Audit:
    store = Audit("sqlite+aiosqlite:///:memory:")
    await store.start()
    return store


async def test_every_example_passes_the_real_assistant_on_the_made_up_hospital(audit: Audit) -> None:
    failed = []
    for index, case in enumerate(item_cases()):
        row, why = await build_flows.record(case, f"{case['id']}#{index}", audit)
        if row is None:
            failed.append((case["turns"], why))
    assert not failed, failed[:5]


async def test_a_case_can_say_which_rights_the_user_has(audit: Audit) -> None:
    case = next(c for c in item_cases() if c["kind"] == "denied")
    row, why = await build_flows.record(case, "x#1", audit)
    assert row is not None, why
    system = row["samples"][0]["messages"][-1]["content"] if row["samples"][0]["messages"][-1]["role"] == "user" else ""
    assert "item.create" in system  # the "User lacks" line the model reads


def test_a_name_that_carries_its_strength_stays_whole_in_the_name() -> None:
    """The first live failure: "Zorvex Test Tablet 250 mg" must not lose its strength or move to the code."""
    withs = [n for n in NAMES if any(ch.isdigit() for ch in n)]
    assert len(withs) >= 2
    hits = [c for c in item_cases() if c["kind"] in ("name", "hsn") and any(
        args.get("name") in withs and "strength" not in args for name, args in calls(c) if name == "new_item")]
    assert len(hits) >= 6
