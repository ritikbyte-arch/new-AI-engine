"""v5 chat training: plain staff language, the real report catalogue, balanced patient approval, and no false claims."""

import asyncio
import re
from collections import Counter
from typing import Any

import httpx
import pytest

from app.persistence.audit import Audit
from training import flows_v5
from training.build_flows import false_claim, record
from training.seeds import PATIENT_DATASETS, golden, names_approval
from training.world import World
from training.world_reports import FULL_DATASETS

ALL = flows_v5.cases()


def kind(name: str) -> list[dict[str, Any]]:
    return [c for c in ALL if c["kind"] == name]


def test_every_group_is_taught_in_english_hinglish_and_hindi() -> None:
    for name in {c["kind"] for c in ALL}:
        assert {c["lang"] for c in kind(name)} == {"en", "hinglish", "hi"}, name


def test_no_sentence_is_taught_twice_and_none_is_a_golden_question() -> None:
    said = Counter((tuple(c["turns"]), c.get("approved"), tuple(sorted(c.get("caps", []))) == ()) for c in ALL)
    assert max(said.values()) == 1, said.most_common(1)
    asked = {t.strip().lower() for c in golden() for t in c["turns"][-1:]}
    # the patient questions come from v4.1's list, which holds some golden ones: the build leaves those out
    assert not [c["id"] for c in ALL if "-pat" not in c["id"] and len(c["turns"]) == 1 and c["turns"][0].strip().lower() in asked]


def test_showing_an_approved_patient_list_is_taught_as_often_as_refusing_one() -> None:
    """v4.1 saw 174 refusals and 54 shown lists, and refused lists the hospital had approved."""
    shown, refused = kind("patok"), kind("patoff")
    assert len(shown) >= len(refused) >= 100
    for case in shown:
        assert case["approved"] and case["steps"][0][0][0][0] == "run_report" and case["component"] == "table"
        assert case["steps"][0][0][0][1]["dataset"] in PATIENT_DATASETS
    for case in refused:
        assert names_approval(case["steps"][0][0]) and case["absent"] == ["table"]


def test_a_question_about_disease_or_dose_is_always_declined_as_clinical() -> None:
    cases = kind("clinical")
    assert len({c["id"] for c in cases}) >= 30
    for case in cases:
        assert case["steps"][0][0] == [("decline", {"kind": "clinical", "language": case["lang"]})]


def test_a_quantity_said_in_words_reaches_the_tool_as_a_number() -> None:
    words = [c for c in kind("order") if re.search(r"\b(bees|pachaas|das|sau|darjan|twenty|fifty)\b|बीस|पचास|दस|सौ", c["turns"][0])]
    assert len(words) >= 20
    for case in words:
        assert all(isinstance(i["quantity"], int) and i["quantity"] > 0 for i in case["steps"][0][0][0][1]["items"])


def test_a_name_said_in_hindi_letters_is_passed_in_english_letters() -> None:
    for case in ALL:
        for step in case["steps"]:
            for name, args in step[0] if isinstance(step[0], list) else []:
                if name not in ("search_help",):
                    assert not re.search(r"[ऀ-ॿ]", str(args)), (case["id"], args)


def test_the_catalogue_is_the_one_his_has() -> None:
    assert {d["key"] for d in FULL_DATASETS} == {
        "storeItem", "purchaseOrder", "stockReceiving", "purchaseRequest", "itemStock", "pharmacySale", "todayActivity",
        "lowStock", "availableBeds", "opdPatient", "labTest", "ipdBill", "admittedPatient"}
    fields = {d["key"]: {f["name"] for f in d["fields"]} for d in FULL_DATASETS}
    for case in ALL:
        for step in case["steps"]:
            for name, args in step[0] if isinstance(step[0], list) else []:
                if name == "run_report":
                    used = {f["field"] for f in args.get("filters", [])} | {args.get("group_by"), args.get("sum_field")} - {None, ""}
                    assert used - {None, ""} <= fields[args["dataset"]], case["id"]


async def test_the_full_catalogue_hospital_answers_the_report_that_was_asked() -> None:
    http: httpx.AsyncClient = World(full=True).client()
    reply = await http.post("http://his/api/internal/ai/v1/reports/query", json={
        "dataset": "itemStock", "filters": [{"field": "item", "op": "contains", "value": "Cetirizine 10mg Tab"}]})
    await http.aclose()
    data = reply.json()["data"]
    assert data["title"] == "Item stock" and data["rows"][0][0] == "CETIRIZINE 10MG TAB"


@pytest.mark.parametrize(("text", "shown", "filled", "bad"), [
    ("Details neeche hain.", [], False, True), ("Details neeche hain.", ["table"], False, False),
    ("जानकारी नीचे है।", ["buttons"], False, True), ("Here are the details.", ["record_card"], False, False),
    ("Form bhar diya hai, abhi save nahi hua.", [], False, True), ("Form bhar diya hai, abhi save nahi hua.", [], True, False),
    ("Koi record nahi mila.", [], False, False),
])
def test_a_reply_may_not_claim_what_was_not_shown_or_filled(text: str, shown: list[str], filled: bool, bad: bool) -> None:
    """v4.1 was taught "Details neeche hain" after NO_PERMISSION, in 45 rows."""
    assert bool(false_claim(text, shown, filled)) is bad


@pytest.mark.parametrize("name", sorted({c["kind"] for c in ALL}))
def test_a_sample_of_every_group_passes_through_the_real_assistant(name: str) -> None:
    async def go() -> list[tuple[str, list[str]]]:
        audit = Audit("sqlite+aiosqlite:///:memory:")
        await audit.start()
        picked = kind(name)
        out = []
        for case in picked[:: max(1, len(picked) // 9)]:
            row, why = await record(case, case["id"], audit)
            if row is None:
                out.append((case["turns"][-1], why))
        return out
    failed = asyncio.run(go())
    assert len(failed) <= 1, failed  # a wording the tool scope cannot place is dropped by the build, never taught
