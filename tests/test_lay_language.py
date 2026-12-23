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


@pytest.mark.parametrize("message", [
    "aaj kitni dawai bikhi", "aaj kitni dawai biki", "aaj kitna maal bika", "aaj dawai kitni bech di",
    "aaj ki sale kitni hui", "aj ki bikree kitni hui", "आज कितनी दवाई बिकी",
])
def test_every_way_of_asking_what_sold_today_runs_the_sales_report(message: str) -> None:
    found = lay_reports.match(message)
    assert isinstance(found, lay_reports.Report) and found.dataset == "pharmacySale"


@pytest.mark.parametrize("message", [
    "abhi ward mein kitne mareez admit hain", "kitne patient admit hain abhi", "how many patients are admitted",
    "abhi kitne mareez bharti hain",
])
def test_how_many_are_admitted_runs_the_admitted_patient_report(message: str) -> None:
    found = lay_reports.match(message)
    assert isinstance(found, lay_reports.Report) and found.dataset == "admittedPatient"


@pytest.mark.parametrize("message", [
    "sister general ward mein bed khali hai kya", "kaun kaun se bed khali hain", "khali bed kitne hain",
    "how many beds are free", "bed available hai kya",
])
def test_free_bed_questions_run_the_available_beds_report(message: str) -> None:
    found = lay_reports.match(message)
    assert isinstance(found, lay_reports.Report) and found.dataset == "availableBeds"


@pytest.mark.parametrize("message", [
    "naye mareez ko admit karna hai", "is patient ko admit kar do", "bed 4 wale patient ko shift karo",
    "patient ko admit karne ke liye kitne documents chahiye",
])
def test_admitting_or_moving_someone_is_not_a_bed_report(message: str) -> None:
    found = lay_reports.match(message)
    assert not (isinstance(found, lay_reports.Report) and found.dataset in ("admittedPatient", "availableBeds"))


# --- live chat 2026-12-22, second round -------------------------------------------------------------------------

def test_a_question_about_one_vendor_detail_is_not_a_stock_question() -> None:
    for message in ("Sharma Medicals ka credit period kitna hai", "Sharma ka phone number kya hai", "XYZ ka GSTIN kitna hai"):
        assert lay_reports.match(message) is None


@pytest.mark.parametrize("message", ["bhai aaj ka collection kitna hua", "aaj ka collection batao", "today's collection"])
def test_todays_collection_is_the_today_activity_report(message: str) -> None:
    found = lay_reports.match(message)
    assert isinstance(found, lay_reports.Report) and found.dataset == "todayActivity"


@pytest.mark.parametrize("message", ["pichle hafte kitne PO bane the", "how many purchase orders last week", "pichle hafte kitne purchase order bane"])
def test_last_weeks_purchase_orders_are_counted_for_that_week(message: str) -> None:
    found = lay_reports.match(message)
    assert isinstance(found, lay_reports.Report) and found.dataset == "purchaseOrder" and found.from_date == "last week"


@pytest.mark.parametrize("message", ["Cipla ka short code kya hai", "Sharma Medicals ka GSTIN kya hai", "Zydus ka short code batao"])
def test_a_detail_question_never_offers_the_open_form_to_the_model(message: str) -> None:
    from app.forms.form import Draft

    state = State()
    state.draft = Draft(module="rack")
    offered = needed(message, "medical-store-master?tab=rack", state) or set()
    assert "set_fields" not in offered and {"vendor", "manufacturer"} <= offered


@pytest.mark.parametrize("message", ["thanks", "thanks, bahut badiya", "shukriya", "dhanyavad", "ok thanks", "धन्यवाद", "theek hai shukriya"])
def test_thanks_gets_a_polite_fixed_reply(message: str) -> None:
    from app.orchestration import small_talk

    assert small_talk.is_thanks(message)


def test_a_thanks_sentence_with_a_task_is_still_a_task() -> None:
    from app.orchestration import small_talk

    assert not small_talk.is_thanks("thanks, ab vendor list dikhao")


def test_help_for_printing_says_there_is_none() -> None:
    from app.agents.knowledge_agent import has_answer
    from app.knowledge.search import search

    assert not has_answer("print bill", search("print bill"))
    assert has_answer("add vendor", search("add vendor"))


async def test_the_open_screen_tool_accepts_capitals_and_spaces(engine: Orchestrator, script: Script) -> None:
    script.steps = [[("open_screen", {"screen": "OPD-Billing"})], "OPD Billing khul gayi."]

    reply = await engine.handle(identity(), Request("mujhe wo jagah dikhao jahan OPD ka bill banta hai"))

    assert [(c.type, c.route) for c in reply.commands] == [("navigate", "opd-billing")]


@pytest.mark.parametrize("message", [
    "सप्लायर से Paracetamol के 20 पैक मंगवाने हैं",  # Hindi: the word was not matched, so no order tool was offered
    "we need 20 packs of Paracetamol from the supplier",
    "please order Paracetamol 20 packs",
])
def test_ordering_in_hindi_and_plain_english_also_offers_the_order_tools(message: str) -> None:
    offered = needed(message, "dashboard", State())
    assert offered and {"draft_purchase_order", "draft_purchase_request"} <= offered and "vendor" not in offered


@pytest.mark.parametrize("message", ["नया मैन्युफैक्चरर Zenith Test Labs जोड़ो", "मैन्यूफैक्चरर मास्टर खोलो"])
def test_hindi_spellings_of_manufacturer_offer_the_manufacturer_tools(message: str) -> None:
    offered = needed(message, "dashboard", State())
    assert offered and "manufacturer" in offered
