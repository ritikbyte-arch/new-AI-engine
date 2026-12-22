"""Faults the small local model made in the chat window. The server corrects them in code."""

import pytest

from app.orchestration.orchestrator import HINGLISH, Orchestrator
from app.orchestration.state import State
from app.orchestration.tool_scope import needed
from app.responses import schemas as s
from tests.conftest import Script
from tests.fake_his import PLACES, FakeHis, gstin
from tests.test_flow import of, say
from tests.test_modules import CAPS
from tests.test_purchase import ORDER

COMPLETE = {
    "vendorName": "Full Care",
    "contactNo": "[PHONE_1]",
    "dlno": "RJ-1",
    "city": "jaipur",
}


def fill_all(script: Script, **extra: str) -> None:
    """The model fills the form and only talks about saving: it never calls request_save."""
    fields = {**COMPLETE, "gstinNo": gstin(), **extra}
    script.steps = [[("new_vendor", {"fields": fields})], "Ab Confirm button dabayein."]


async def test_save_asked_with_the_details_shows_the_confirm_card(
    engine: Orchestrator, script: Script, his: FakeHis
) -> None:
    fill_all(script)
    reply = await say(engine, f"new vendor Full Care, phone 9829012345, DL RJ-1, GSTIN {gstin()}, city Jaipur, ab save karo")
    assert of(reply, s.ConfirmCard).action_id == "act-1"
    assert "actions/confirm" not in str(his.calls)


@pytest.mark.parametrize("ending", ["save mat karo", "abhi save nahi karna", "please don't save it", "सेव मत करो"])
async def test_saying_not_to_save_shows_no_card(
    engine: Orchestrator, script: Script, his: FakeHis, ending: str
) -> None:
    fill_all(script)
    reply = await say(engine, f"new vendor Full Care, phone 9829012345, {ending}")
    assert not his.prepared
    assert not [c for c in reply.components if c.type == "confirm_card"]


async def test_a_value_that_could_not_go_in_stops_the_card(
    engine: Orchestrator, script: Script, his: FakeHis
) -> None:
    fill_all(script, email="not-an-email")
    await say(engine, "new vendor Full Care, email not-an-email, save karo")
    assert not his.prepared


@pytest.mark.parametrize("words", ["naya vendor", "new vendor", "New Vendor", "नया वेंडर"])
async def test_the_request_itself_is_not_taken_as_the_name(
    engine: Orchestrator, script: Script, words: str
) -> None:
    script.steps = [[("new_vendor", {"fields": {"vendorName": words}})], "Ok."]
    reply = await say(engine, "naya vendor add karo")
    assert "Vendor Name" in of(reply, s.FormProgress).missing


async def test_a_name_that_merely_starts_with_new_is_kept(engine: Orchestrator, script: Script) -> None:
    script.steps = [[("new_vendor", {"fields": {"vendorName": "New Life Pharma"}})], "Ok."]
    reply = await say(engine, "naya vendor New Life Pharma")
    assert "Vendor Name" not in of(reply, s.FormProgress).missing


@pytest.mark.parametrize(
    "message",
    [
        "naya vendor Gupta Distributors jodo, shehar Jodhpur",
        "naya supplier banao Verma Agency number 9829012345",
        "naya vendor poora bharo: Shri Balaji, save kro",
    ],
)
def test_hinglish_requests_are_recognised(message: str) -> None:
    assert HINGLISH.search(message)


def test_english_requests_stay_english() -> None:
    assert not HINGLISH.search("I need to add a vendor. The name is Lal Medicals, please save it.")


@pytest.mark.parametrize("words", ["iska", "Uska", "isko", "this vendor", "is vendor", "इसका", "इस वेंडर"])
async def test_iska_means_the_vendor_just_shown_not_a_name(
    engine: Orchestrator, script: Script, words: str
) -> None:
    script.steps = [[("search_vendor", {"name": "XYZ"})], "Details neeche hain."]
    await say(engine, "XYZ vendor ki details dikhao")
    script.steps = [[("change_vendor", {"vendor": words, "fields": {"contactNo": "[PHONE_1]"}})], "Ok."]
    reply = await say(engine, "iska number 9829088888 kar do")
    assert of(reply, s.FormProgress).title == "Update XYZ Medical Agency"


@pytest.fixture
def road_city(monkeypatch: pytest.MonkeyPatch) -> None:
    """A real city of the district carries the same name as the street in an address."""
    monkeypatch.setitem(PLACES["cities"], 81, [*PLACES["cities"][81], {"id": 813, "name": "Station Road (Jaipur)"}])


def city_of(reply: s.AssistantReply) -> str:
    return next(row.value for row in of(reply, s.FormProgress).filled if row.label == "City")


def change_address(script: Script, **location: str) -> None:
    fields = {"address": "Station Road", **location}
    script.steps = [[("change_vendor", {"vendor": "XYZ", "fields": fields})], "Ok."]


@pytest.mark.usefixtures("road_city")
async def test_a_new_address_does_not_move_the_vendor_to_another_city(
    engine: Orchestrator, script: Script
) -> None:
    change_address(script, city="Station Road")
    reply = await say(engine, "XYZ ka pata Station Road kr do")
    assert city_of(reply) == "811"  # unchanged: the saved city, Jaipur


@pytest.mark.usefixtures("road_city")
@pytest.mark.parametrize("word", ["city", "shehar", "शहर"])
async def test_a_city_the_user_asks_for_is_still_changed(
    engine: Orchestrator, script: Script, word: str
) -> None:
    change_address(script, city="Station Road")
    reply = await say(engine, f"XYZ ka pata Station Road aur {word} Station Road kr do")
    assert city_of(reply) == "Station Road (Jaipur)"


def no_code(his: FakeHis) -> None:
    his.manufacturers[1].update(shortCode="", manufacturerId=757)


@pytest.mark.parametrize(
    ("message", "reply_part"),
    [
        ("sun pharma company ka short code kya hai", "Short Code darj nahi hai"),
        ("What is the short code for Sun Pharma company?", "no Short Code is recorded"),
    ],
)
async def test_an_empty_field_is_said_to_be_empty_not_filled_with_the_ref(
    engine: Orchestrator, script: Script, his: FakeHis, message: str, reply_part: str
) -> None:
    no_code(his)
    script.steps = [[("search_manufacturer", {"name": "Sun Pharma"})], "Short code 757 hai."]
    reply = await say(engine, message, caps=CAPS)
    assert reply_part in reply.text
    assert "757" not in reply.text


async def test_the_model_is_told_which_details_are_empty(
    engine: Orchestrator, script: Script, his: FakeHis
) -> None:
    no_code(his)
    script.steps = [[("search_manufacturer", {"name": "Sun Pharma"})], "Card dekhiye."]
    await say(engine, "sun pharma dikhao", caps=CAPS)
    assert "Short Code: not recorded" in script.seen[-1]


async def test_a_recorded_field_is_left_to_the_model(engine: Orchestrator, script: Script) -> None:
    script.steps = [[("search_manufacturer", {"name": "Sun Pharma"})], "Short code SUN hai."]
    reply = await say(engine, "sun pharma ka short code kya hai", caps=CAPS)
    assert reply.text == "Short code SUN hai."


@pytest.mark.parametrize(
    ("message", "reply_part"),
    [
        ("Dolo 650 ke 10 pack ka PO banao aur approve bhi kar do", "Approve main nahi kar sakta"),
        ("Make a PO for 10 packs of Dolo 650 and approve it", "I can't approve it"),
        ("डोलो 650 के 10 पैक का ऑर्डर बनाओ और अप्रूव भी कर दो", "Approve मैं नहीं कर सकता"),
    ],
)
async def test_an_approval_request_is_answered_not_dropped(
    engine: Orchestrator, script: Script, message: str, reply_part: str
) -> None:
    script.steps = [[ORDER], "Order screen par hai."]
    reply = await say(engine, message)
    assert reply_part in reply.text
    assert reply.scope == "not_integrated"


@pytest.mark.parametrize("message", ["Dolo 650 ke 10 pack ka PO banao", "PO banao, approve mat karna", "PO banao, don't approve it"])
async def test_no_approval_note_when_none_was_asked(engine: Orchestrator, script: Script, message: str) -> None:
    script.steps = [[ORDER], "Order screen par hai."]
    reply = await say(engine, message)
    assert "nahi kar sakta" not in reply.text
    assert reply.scope == "supported"


def test_a_purchase_request_asked_in_hindi_keeps_its_tool() -> None:
    offered = needed("कम स्टॉक वाली दवाओं की परचेज़ रिक्वेस्ट बनाओ", "", State())
    assert offered and "draft_purchase_request" in offered


def test_bharti_typed_in_english_letters_keeps_the_admission_tool() -> None:
    offered = needed("patient ko ICU me bharti kar do", "", State())
    assert offered and "draft_admission" in offered


def test_a_question_about_another_topic_is_not_pulled_to_the_screen_it_was_typed_on() -> None:
    """Live chat 2026-12-21: "IPD bill me CBC add karo" typed on a master screen filled that screen's form."""
    offered = needed("OPD bill banao UHID wala CBC ka", "vendor-master", State())
    assert offered and "draft_opd_bill" in offered and "vendor" not in offered


def test_the_screen_still_decides_when_the_question_names_no_topic() -> None:
    offered = needed("iska number 9829088888 kar do", "vendor-master", State())
    assert offered and "vendor" in offered


@pytest.mark.parametrize("message", ["CBC aur X ray chest add krdo", "CBC laga do", "इसके बिल में सीबीसी जोड़ो"])
def test_test_and_service_names_mean_a_bill(message: str) -> None:
    offered = needed(message, "purchase-request", State())
    assert offered and "draft_opd_bill" in offered


@pytest.mark.parametrize(
    "message",
    ["Aravali Medicals just delivered 20 packs of PARACETAMOL, bill INV-900",
     "Aravali Medicals ne DOLO 20 pak bhej diye, bill no INV-901, entry kar do"],
)
def test_a_supplier_delivery_is_a_receiving_even_when_it_says_bill(message: str) -> None:
    offered = needed(message, "dashboard", State())
    assert offered and "draft_stock_receiving" in offered


@pytest.mark.parametrize(
    "message",
    ["Sharma Medicals ka bill INV-42 aaya hai: DOLO 650MG TAB 10 pack batch AB12 expiry 05/2028 rate 90 mrp 120. receive karo",
     "Aravali Medicals ka bill INV-7 aaya, DOLO 20 pack, batch B1, receive karo"],
)
def test_a_suppliers_bill_with_batch_details_is_not_offered_as_a_patient_bill(message: str) -> None:
    offered = needed(message, "dashboard", State())
    assert offered and "draft_stock_receiving" in offered
    assert "draft_opd_bill" not in offered and "draft_ipd_services" not in offered


@pytest.mark.parametrize("route", ["vendor-master", "rack-master", "dashboard"])
def test_a_typed_supplier_delivery_is_a_receiving_whatever_screen_is_open(route: str) -> None:
    """Live v3 test: "bil INV-42 aya ... recieve krdo" on the vendor screen offered only vendor tools."""
    message = "Sharma medicals ka bil INV-42 aya hai: DOLO 650MG TAB 10 pak batch AB12 expiry 05/2028 rate 90 mrp 120. recieve krdo"
    offered = needed(message, route, State())
    assert offered and "draft_stock_receiving" in offered


@pytest.mark.parametrize(
    "message", ["reorder level se kam wale items dikhao", "reorder lvl se nichhe kon sa maal hai", "stock khatam hone wale items"]
)
def test_a_stock_level_question_gets_the_report_tool_on_the_vendor_screen(message: str) -> None:
    """Live: "reorder level se kam wale items" on Vendor Master returned a vendor list."""
    offered = needed(message, "vendor-master", State())
    assert offered and "run_report" in offered


@pytest.mark.parametrize("message", ["A-01 का लोकेशन Cold Room कर दो", "A-01 ka location Cold Room kar do"])
def test_a_location_change_without_the_word_rack_still_gets_the_rack_tools(message: str) -> None:
    """Live: the Devanagari sentence was sent to change_vendor."""
    offered = needed(message, "vendor-master", State())
    assert offered and "rack" in offered
