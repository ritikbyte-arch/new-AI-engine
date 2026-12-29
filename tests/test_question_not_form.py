"""A question about lists or counts must reach the report tool, never open a form (found building the v5 training data)."""

from typing import Any, cast

import pytest

from app.agents import admission_agent, discharge_agent
from app.agents.context import Turn
from app.core.settings import get_settings
from app.orchestration import tool_scope
from app.orchestration.orchestrator import HINGLISH
from app.orchestration.state import Order, State
from app.privacy.masking import Masker
from tests.conftest import identity


def _turn(message: str) -> Turn:
    # opening a screen calls nothing in HIS, so no connector is needed
    return Turn(identity(frozenset({"ipdAdmission.create"})), cast(Any, None), get_settings(), State(), Masker(), message=message)


@pytest.mark.parametrize("message", [
    "how many admissions today", "aaj kitne naye admission hue", "आज कितने नए एडमिशन हुए", "भर्ती मरीज़ों की सूची दिखाओ",
    "अभी कितने मरीज़ भर्ती हैं", "bharti mareezon ki list chahiye", "abhi kaun kaun bharti hai", "aaj kittne log admit hain",
])
def test_asking_who_or_how_many_are_admitted_does_not_open_the_admission_screen(message: str) -> None:
    turn = _turn(message)
    assert admission_agent.open_if_no_details(turn, "dashboard", "en") == "" and not turn.commands


@pytest.mark.parametrize("message", ["patient ko admit karo", "naya admission karna hai", "मरीज़ को भर्ती करो", "admission screen dikhao"])
def test_a_request_to_admit_still_opens_it(message: str) -> None:
    turn = _turn(message)
    assert admission_agent.open_if_no_details(turn, "dashboard", "en") and turn.commands


def test_a_discharge_count_is_a_question_and_a_discharge_is_still_guided() -> None:
    for message in ("aaj kitne discharge hue", "आज कितने डिस्चार्ज हुए", "how many discharges today"):
        assert discharge_agent.where_to_do_it(message, "dashboard", "en") == "", message
    assert discharge_agent.where_to_do_it("patient ko discharge karo", "dashboard", "en")


@pytest.mark.parametrize(("message", "tool"), [
    ("change the email of Aravali Medicals to accounts0@aravali.example", "change_vendor"),  # "count" is inside "accounts"
    ("vendor wise purchase amount this month", "run_report"),
    ("pharmacy mein kya mangwana padega", "run_report"),
    ("rack B-02 mein kaun sa item hai", "run_report"),
    ("इस महीने किस वेंडर को कितने का ऑर्डर दिया", "run_report"),
])
def test_the_tool_the_question_needs_is_offered(message: str, tool: str) -> None:
    topics = tool_scope.needed(message, "dashboard", State())
    assert topics is None or tool_scope.wanted(tool, topics)


def test_a_count_question_still_offers_only_the_report() -> None:
    assert tool_scope.needed("vendor count batao", "dashboard", State()) == {"vendor", "run_report"}


@pytest.mark.parametrize("message", ["hsn 30049099 aur gst 12 daal do", "dosage form Tablet, purchase unit Strip rakho", "PO kahan milegi", "ward ke liye order", "ye wali dawai"])
def test_everyday_hinglish_is_recognised_so_the_reply_stays_in_hinglish(message: str) -> None:
    assert HINGLISH.search(message)


@pytest.mark.parametrize("message", ["add vendor Nova Traders, city Sanganer", "do we have this in stock", "show me the list to order", "set GST to 12 for the item"])
def test_plain_english_is_not_taken_for_hinglish(message: str) -> None:
    assert not HINGLISH.search(message)


@pytest.mark.parametrize(("message", "tool"), [
    ("Aravali Medicals ke credit days 20 kar do", "change_vendor"), ("Aravali Medicals के क्रेडिट दिन 20 कर दो", "change_vendor"),
    ("ab isko vendor ke hisaab se dikhao", "run_report"), ("split that by supplier", "run_report"), ("amount for each vendor", "run_report"),
    ("total amount batao", "run_report"), ("टोटल अमाउंट बताओ", "run_report"), ("dolo ka stok kitna pada hai", "run_report"),
    ("Dolo 20 ki jagah 30 pack kar do", "draft_purchase_order"),
])
def test_an_order_on_the_screen_does_not_hide_the_tool_that_was_asked_for(message: str, tool: str) -> None:
    """Found while recording training chats (2026-12-28): only the order's tool was offered, so no model could answer."""
    order = Order(draft_id="d", version=1, store_type="Medical", vendor="Aravali Medicals", lines=["DOLO 650MG TAB x 20"])
    topics = tool_scope.needed(message, "purchase-order", State(order=order))
    assert topics is None or tool_scope.wanted(tool, topics)
