"""Patient registration: read by code, never sent to a model, never kept; the screen's Save is the only write."""

from typing import Any

import pytest

from app.orchestration import registration
from app.orchestration.orchestrator import Orchestrator, Request
from tests.conftest import Script, identity

FRONT_DESK = frozenset({"patientRegistration.create"})
SAID = "naya patient register karo: naam Ramesh Kumar Sharma, 45 saal, male, mobile 9876543210"


def values(reply: Any) -> dict[str, str]:
    patch = next(c for c in reply.commands if c.type == "patch_fields")
    assert patch.form_id == "patientRegistrationForm"
    return dict(patch.values)


async def test_the_details_fill_the_screen_and_reach_no_model(engine: Orchestrator, script: Script) -> None:
    reply = await engine.handle(identity(FRONT_DESK), Request(SAID))

    assert next(c for c in reply.commands if c.type == "navigate").route == "patient-registration"
    assert values(reply) == {
        "firstName": "Ramesh", "middleName": "Kumar", "lastName": "Sharma",
        "ageYears": "45", "gender": "Male", "mobile": "9876543210",
    }
    assert script.seen == [] and reply.meta["private"] is True
    assert "Ramesh" not in reply.text and "9876543210" not in reply.text


async def test_nothing_personal_is_kept(engine: Orchestrator, script: Script) -> None:
    await engine.handle(identity(FRONT_DESK), Request(SAID))
    kept = (await engine.store.load(identity(FRONT_DESK).scope_key)).model_dump_json()
    assert "Ramesh" not in kept and "9876543210" not in kept
    script.steps = ["Theek hai."]
    await engine.handle(identity(FRONT_DESK), Request("theek hai"))
    assert "Ramesh" not in " ".join(script.seen) and "9876543210" not in " ".join(script.seen)


async def test_a_correction_changes_only_what_was_said(engine: Orchestrator, script: Script) -> None:
    first = await engine.handle(identity(FRONT_DESK), Request(SAID))
    second = await engine.handle(identity(FRONT_DESK), Request("age 46 kar do"))

    assert values(second) == {"ageYears": "46"} and script.seen == []
    a = next(c for c in first.commands if c.type == "patch_fields")
    b = next(c for c in second.commands if c.type == "patch_fields")
    assert (a.draft_id, b.version) == (b.draft_id, a.version + 1)
    third = await engine.handle(identity(FRONT_DESK), Request("sahi naam Rakesh Verma hai"))
    assert values(third) == {"firstName": "Rakesh", "lastName": "Verma"} and script.seen == []


async def test_without_the_screen_it_is_refused_and_still_private(engine: Orchestrator, script: Script) -> None:
    reply = await engine.handle(identity(), Request(SAID))

    assert reply.commands == [] and reply.scope == "no_permission" and script.seen == []


@pytest.mark.parametrize(
    "message",
    [
        "patient registration kaise karte hain",
        "aaj kitne patient register hue",
        "naya vendor add karo naam Sharma Medicals, mobile 9876543210",
    ],
)
async def test_other_questions_still_go_to_the_model(engine: Orchestrator, script: Script, message: str) -> None:
    script.steps = ["Theek hai."]
    reply = await engine.handle(identity(FRONT_DESK), Request(message))
    assert script.seen and not reply.meta.get("private")


async def test_a_name_in_hindi_letters_is_asked_in_english_not_sent_to_a_model(
    engine: Orchestrator, script: Script
) -> None:
    reply = await engine.handle(identity(FRONT_DESK), Request("नया मरीज़ रजिस्टर करो, नाम रमेश, 30 साल, पुरुष"))

    assert values(reply) == {"ageYears": "30", "gender": "Male"}
    assert "English" in reply.text and script.seen == []


async def test_a_woman_without_a_title_is_asked_to_choose_it(engine: Orchestrator, script: Script) -> None:
    reply = await engine.handle(identity(FRONT_DESK), Request("naya patient register karo: naam Sita, female"))

    assert "Title" in reply.text and "title" not in values(reply)


@pytest.mark.parametrize(
    "question",
    [
        "patient registration me middle name zaroori hai kya?",
        "patient register karte waqt mobile number required hai?",
        "is last name mandatory in patient registration?",
    ],
)
@pytest.mark.parametrize("active", [False, True])
def test_a_question_about_the_form_is_never_filled_into_it(question: str, active: bool) -> None:
    assert registration.read(question, active) is None
