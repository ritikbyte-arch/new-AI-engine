"""v5 training rows for the faults of the live test on 2026-12-28 (training/flows_v5_live.py)."""

import re
from typing import Any

import pytest

from app.persistence.audit import Audit
from training import flows_v5, flows_v5_live
from training.build_flows import record
from training.flows import LANGS
from training.seeds import golden

ALL = flows_v5_live.cases()
DRAFTS = ("draft_purchase_order", "draft_purchase_request")


def kind(name: str) -> list[dict[str, Any]]:
    return [c for c in ALL if c["kind"] == name]


def last_call(case: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    name, args = case["steps"][-1][0][0]
    return name, args


def test_every_group_is_taught_in_english_hinglish_and_hindi() -> None:
    for name in {c["kind"] for c in ALL}:
        assert {c["lang"] for c in kind(name)} == set(LANGS), name


def test_none_of_the_chats_is_a_golden_question() -> None:
    asked = {tuple(t.strip().lower() for t in c["turns"]) for c in golden()}
    assert not [c["turns"] for c in ALL if tuple(t.strip().lower() for t in c["turns"]) in asked]


def test_a_changed_order_is_always_the_full_list_with_its_vendor() -> None:
    """v4.1 sent only the new item, and the rest of the order was gone."""
    changed = [c for c in kind("draft") if len(c["turns"]) > 1]
    assert len(changed) > 500
    for case in changed:
        name, args = last_call(case)
        assert name in DRAFTS and args["items"] and all(i["quantity"] > 0 for i in args["items"])
        assert "separate" in case["turns"][-1] or args.get("vendor") or args.get("to_department") or "live-ponew" in case["id"], case["turns"]
        sent = {f"{i['name'].upper()} {i['quantity']}" for i in args["items"]}
        assert sent <= {row.upper() for row in case["rows"]}, case["id"]
        assert not {i["name"].upper() for i in args["items"]} & set(case["rows_absent"])


def test_a_total_names_the_amount_and_wise_names_the_group() -> None:
    for case in kind("report"):
        _, args = last_call(case)
        if "live-total" in case["id"] or "live-thentotal" in case["id"]:
            assert args["sum_field"] and "group_by" not in args and re.search(r"\d", case["steps"][-1][1])
        if "live-wise" in case["id"] or "live-thenwise" in case["id"]:
            assert args["group_by"] and args["sum_field"]


def test_no_report_row_teaches_a_calendar_date() -> None:
    """80 rows of the first v5 build said 2026-12-01 for "this month": a model would ask for December for ever."""
    for case in [*ALL, *flows_v5.cases()]:
        for calls, _ in (step for step in case["steps"] if len(step) == 2):
            for name, args in calls if isinstance(calls, list) else []:
                if name == "run_report":
                    assert not re.search(r"\d{4}-\d{2}", f"{args.get('from_date')} {args.get('to_date')}"), case["id"]


def test_nothing_found_is_said_and_never_called_shown() -> None:
    for case in [*kind("empty"), *kind("missing")]:
        assert not re.search(r"neeche|below|नीचे", case["steps"][0][1]), case["steps"][0][1]


def _one_of_each() -> list[dict[str, Any]]:
    first: dict[str, dict[str, Any]] = {}
    for case in ALL:
        first.setdefault(re.sub(r"\d+.*$|(month|last|week|today)[ab]?-$", "", case["id"].removeprefix("flow-v5-live-")) + case["lang"], case)
    return list(first.values())


@pytest.mark.parametrize("case", _one_of_each(), ids=lambda c: c["id"] + c["lang"])
async def test_the_real_assistant_accepts_the_chat(case: dict[str, Any]) -> None:
    audit = Audit("sqlite+aiosqlite:///:memory:")
    await audit.start()
    row, why = await record(case, case["id"], audit)
    assert row, (case["turns"], why)
