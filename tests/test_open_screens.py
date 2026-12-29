"""Opening a screen by name, with typos and in plain words (live: "stock reciving ka page karo" was refused)."""

import pytest

from app.orchestration import screens, small_talk
from app.orchestration.orchestrator import Orchestrator, Request
from tests.conftest import Script, identity


@pytest.mark.parametrize(
    ("message", "route"),
    [
        ("stock receiving page open karo", "stock-receiving"),
        ("stock recieaving page open karo", "stock-receiving"),
        ("stock reciving ka page karo", "stock-receiving"),
        ("GRN screen kholo", "stock-receiving"),
        ("purchase order kholo", "purchase-order"),
        ("purchse order ka page", "purchase-order"),
        ("purchase request screen open", "purchase-request"),
        ("patient registration kholo", "patient-registration"),
        ("ipd admission page open karo", "ipd-admission"),
        ("medicine sales screen dikhao", "medicine-sales"),
    ],
)
def test_a_screen_named_with_typos_is_found(message: str, route: str) -> None:
    found = screens.find(message)
    assert found is not None and found.route == route


@pytest.mark.parametrize(
    "message",
    [
        "stock receiving kaise karte hain",
        "stock receiving mein kya kya bharna padta hai",
        "Sharma medicals ka bil INV-42 aya hai DOLO 10 pack, stock receiving karo",
        "purchase order banao Sharma se DOLO 10 pack",
        "aaj ki sale kitni hui",
        "vendor list dikhao",
        "is mahine ke GRN dikhao",  # a period asks for the records, not for the screen
        "pichle hafte ke purchase order dikhao",
        "last month stock receiving dikhao",
    ],
)
def test_a_question_or_a_task_is_not_taken_for_an_open_request(message: str) -> None:
    assert screens.find(message) is None


async def test_the_receiving_screen_opens_without_the_model(engine: Orchestrator, script: Script) -> None:
    reply = await engine.handle(identity(), Request("stock reciving ka page karo"))

    assert script.seen == []
    assert [(c.type, c.route) for c in reply.commands] == [("navigate", "stock-receiving")]


@pytest.mark.parametrize("route", ["vendor-master", "medical-store-master"])
def test_delete_on_a_master_screen_needs_no_entity_word(route: str) -> None:
    assert "Inactive" in small_talk.delete_note("ORNIDAZOLE ko delete kar do", "hinglish", route)


def test_delete_elsewhere_is_left_to_the_model() -> None:
    assert small_talk.delete_note("kal wali PO delete kar do", "hinglish", "purchase-order") == ""
