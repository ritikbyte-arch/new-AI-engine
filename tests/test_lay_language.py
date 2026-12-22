"""Faults found when doctors, nurses and pharmacy staff typed in plain Hinglish (live run 2026-12-22)."""

import pytest

from app.orchestration import lay_reports, registration
from app.orchestration.orchestrator import Orchestrator, Request
from app.orchestration.state import State
from app.orchestration.tool_scope import needed
from tests.conftest import ALL_CAPS, Script, identity

STOCK = identity(ALL_CAPS | {"lowStock.read", "stockReceiving.create"})


@pytest.mark.parametrize(
    ("message", "dataset"),
    [
        ("aaj kitne patient aaye hain", "todayActivity"),
        ("kaun si dawai khatam hone wali hai", "lowStock"),
        ("kaun si dawai kam pad rahi hai", "lowStock"),
        ("aaj ki dawai ki bikri kitni hui", "pharmacySale"),
        ("kal ki dawai ki bikri kitni hui", "pharmacySale"),
        ("dolo ki goli kitni bachi hai", "itemStock"),
    ],
)
def test_plain_staff_questions_map_to_the_hospital_report_that_answers_them(message: str, dataset: str) -> None:
    found = lay_reports.match(message)
    assert isinstance(found, lay_reports.Report) and found.dataset == dataset


def test_the_item_in_a_stock_question_becomes_the_filter() -> None:
    found = lay_reports.match("dolo ki goli kitni bachi hai")
    assert isinstance(found, lay_reports.Report)
    assert [(f.field, f.op, f.value.lower()) for f in found.filters] == [("item", "contains", "dolo")]


def test_a_sales_question_carries_its_day() -> None:
    today, yesterday = lay_reports.match("aaj ki bikri kitni hui"), lay_reports.match("kal ki bikri kitni hui")
    assert isinstance(today, lay_reports.Report) and isinstance(yesterday, lay_reports.Report)
    assert (today.from_date, yesterday.from_date) == ("today", "yesterday") and today.to_date == today.from_date


@pytest.mark.parametrize(
    "message",
    [
        "stock kam hai, DOLO 650MG TAB 50 pack ka PO jaldi bana do Sharma Medicals se",
        "Sharma medicals ka bil INV-42 aya hai: DOLO batch AB12 expiry 05/2028 rate 90 mrp 120. recieve krdo",
        "vendor list dikhao",
        "mareez ko bukhar hai kaun si goli likhun",
        "bed 4 khali hai kya",
    ],
)
def test_other_messages_are_left_to_the_model(message: str) -> None:
    assert lay_reports.match(message) is None


@pytest.mark.parametrize("message", ["kaun si dawai ki date nikal rahi hai is mahine", "expiry wali dawai dikhao"])
def test_an_expiry_question_is_answered_honestly_because_no_such_report_exists(message: str) -> None:
    found = lay_reports.match(message)
    assert isinstance(found, str) and "expiry" in found.lower()


def test_yesterdays_collection_is_not_answered_with_todays() -> None:
    found = lay_reports.match("kal kitna paisa aaya hospital mein")
    assert isinstance(found, str) and "aaj" in found


async def test_a_plain_stock_question_runs_the_report_without_the_model(engine: Orchestrator, script: Script) -> None:
    reply = await engine.handle(STOCK, Request("kaun si dawai khatam hone wali hai"))

    assert script.seen == []
    assert any(c.type == "table" for c in reply.components)


async def test_a_stock_report_for_a_user_without_the_right_is_refused_by_code(
    engine: Orchestrator, script: Script
) -> None:
    reply = await engine.handle(identity(frozenset()), Request("kaun si dawai khatam hone wali hai"))

    assert script.seen == [] and reply.scope == "no_permission"


@pytest.mark.parametrize(
    "message", ["doctor sahab ko ek naya patient admit karna hai", "naya patient aaya hai bharti karni hai"]
)
def test_a_new_patient_to_admit_is_not_a_registration(message: str) -> None:
    assert registration.read(message, False) is None


def test_a_plain_new_patient_is_still_a_registration() -> None:
    assert registration.read("naya patient register karna hai", False) == {}


def test_ordering_from_a_supplier_offers_order_tools_not_vendor_tools() -> None:
    offered = needed("paracetamol 500 ke 100 patte mangwane hain supplier se", "dashboard", State())
    assert offered and "draft_purchase_order" in offered and "vendor" not in offered


def test_a_new_vendor_request_still_offers_the_vendor_tools() -> None:
    offered = needed("naya vendor add karo, supplier ko order bhi dena hai", "dashboard", State())
    assert offered and "vendor" in offered


async def test_goods_that_arrived_with_no_item_named_ask_which_item(engine: Orchestrator, script: Script) -> None:
    script.steps = [[("draft_stock_receiving", {"items": [{"name": "maal", "quantity": 1}]})], "Draft ready."]

    reply = await engine.handle(STOCK, Request("supplier se naya maal aaya hai, entry karni hai"))

    assert "maal" not in reply.text and "item" in reply.text.lower()


async def test_a_change_with_no_record_named_asks_which_one(engine: Orchestrator, script: Script) -> None:
    script.steps = [[("change_vendor", {"vendor": "", "fields": {"contactNo": "9829012345"}})], "Form bhar diya hai."]

    reply = await engine.handle(identity(), Request("supplier ka phone number badalna hai"))

    assert "kiska" in reply.text.lower() or "naam" in reply.text.lower()
    assert "koi form nahi bhara" not in reply.text


@pytest.mark.parametrize("message", ["doctor sahab ko ek naya patient admit karna hai", "Dr ji ke liye patient admit karna hai"])
async def test_a_title_is_not_a_doctor_name_so_admit_still_opens_the_admission_screen(
    engine: Orchestrator, script: Script, message: str
) -> None:
    reply = await engine.handle(identity(frozenset({"ipdAdmission.create"})), Request(message))

    assert script.seen == []
    assert [(c.type, c.route) for c in reply.commands] == [("navigate", "ipd-admission")]


@pytest.mark.parametrize("message", ["reorder level se kam wale items dikhao", "reorder lvl se nichhe kon sa maal hai"])
def test_a_reorder_level_question_runs_the_low_stock_report(message: str) -> None:
    found = lay_reports.match(message)
    assert isinstance(found, lay_reports.Report) and found.dataset == "lowStock"
