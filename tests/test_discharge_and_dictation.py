"""Discharge: only type, date and time. Radiology: the doctor's own words, placed by code, never sent to a model."""

from typing import Any

import pytest

from app.orchestration.orchestrator import Orchestrator, Request
from tests.conftest import Script, identity
from tests.fake_his import FakeHis

DISCHARGE = frozenset({"ipdDischarge.fill"})
RADIOLOGY = frozenset({"radiologyReport.create"})
ROUTE = "sample-result-entry/radiology/UHID%2F9/12/34/456"


async def test_discharge_fills_only_type_date_and_time(engine: Orchestrator, script: Script, his: FakeHis) -> None:
    script.steps = [[("draft_discharge", {"discharge_type": "normal", "date": "2026-12-17", "time": "16:30"})], "Ok."]

    reply = await engine.handle(identity(DISCHARGE), Request("normal discharge aaj 4:30 pm", route="ipd-billing"))

    (patch,) = reply.commands
    assert patch.type == "patch_fields" and patch.form_id == "ipdDischargeForm"
    assert patch.values == {"type": "normal", "date": "2026-12-17", "time": "4:30 PM"}
    assert his.prepared == []


async def test_a_date_that_is_not_one_fills_nothing(engine: Orchestrator, script: Script) -> None:
    script.steps = [[("draft_discharge", {"discharge_type": "death", "date": "31-02"})], "Date batayein."]

    reply = await engine.handle(identity(DISCHARGE), Request("death discharge", route="ipd-billing"))

    assert reply.commands == []


async def dictate(engine: Orchestrator, message: str, caps: Any = RADIOLOGY) -> Any:
    return await engine.handle(identity(caps), Request(message, route=ROUTE))


async def test_dictation_goes_to_the_open_report_word_for_word_and_to_no_model(
    engine: Orchestrator, script: Script
) -> None:
    reply = await dictate(engine, "report: Both lung fields are clear.\nImpression: normal study")

    (patch,) = reply.commands
    assert patch.form_id == "radiologyReportForm"
    assert patch.values == {"test": "456", "text": "Both lung fields are clear.\nImpression: normal study"}
    assert script.seen == [] and "lung" not in reply.text and reply.meta["private"] is True


async def test_headings_are_kept_and_hindi_commands_work(engine: Orchestrator, script: Script) -> None:
    findings = await dictate(engine, "Findings: no fracture seen")
    hindi = await dictate(engine, "report mein likho no acute abnormality")

    assert findings.commands[0].values["text"] == "Findings: no fracture seen"
    assert hindi.commands[0].values["text"] == "no acute abnormality"
    assert script.seen == []


async def test_long_text_without_report_word_is_not_sent_to_the_model(engine: Orchestrator, script: Script) -> None:
    reply = await dictate(engine, "the liver is normal in size and shape with no focal lesion seen anywhere")

    assert reply.commands == [] and script.seen == [] and "report:" in reply.text


async def test_a_question_still_reaches_the_assistant(engine: Orchestrator, script: Script) -> None:
    script.steps = ["Save button dabayein."]

    reply = await dictate(engine, "report kaise save karu?")

    assert reply.commands == [] and len(script.seen) == 1


async def test_dictation_needs_the_radiology_right(engine: Orchestrator, script: Script) -> None:
    reply = await dictate(engine, "report: clear", caps=frozenset())

    assert reply.scope == "no_permission" and reply.commands == [] and script.seen == []


async def test_dictation_is_logged_as_dictation_not_as_registration(engine: Orchestrator) -> None:
    who = identity(caps=frozenset({"radiologyReport.create"}))
    route = "sample-result-entry/radiology/GWS/1/1/78/3136"
    await engine.handle(who, Request(message="report: lungs clear", route=route))
    (turn,) = (await engine.audit.overview(who.hosp_id))["recent"]
    assert turn["question"] == "[radiology dictation, not stored]"
    assert "lungs clear" not in str(turn)


@pytest.mark.parametrize(
    "message, words",
    [
        ("normal discharge karo", "IPD Billing"),
        ("iss mareez ka LAMA discharge bhar do", "IPD Billing"),
        ("इस मरीज़ का LAMA discharge भर दो", "आईपीडी बिलिंग"),
        ("Please process the normal discharge.", "IPD Billing"),
    ],
)
async def test_discharge_asked_on_another_screen_says_where_to_open_the_patient(
    engine: Orchestrator, script: Script, message: str, words: str
) -> None:
    """Live chat 2026-12-21: it said "not in our software". It is; the patient must be open on the Discharge tab."""
    reply = await engine.handle(identity(DISCHARGE), Request(message, route="vendor-master"))  # no model step is scripted

    assert words in reply.text and "Discharge" in reply.text
    assert reply.commands == [] and reply.scope == "supported"


async def test_a_how_to_question_about_discharge_still_goes_to_help(engine: Orchestrator, script: Script) -> None:
    script.steps = [[("search_help", {"question": "discharge kaise karte hain"})], "Help dekhiye."]
    reply = await engine.handle(identity(DISCHARGE), Request("discharge kaise karte hain", route="vendor-master"))
    assert "search_help" in reply.meta["tools"]


def test_a_word_that_only_contains_discharge_is_not_a_discharge_request() -> None:
    from app.agents import discharge_agent

    asked = "ABDM v6.5.0 DischargeSummaryRecord: does Composition.status have mustSupport?"
    assert discharge_agent.where_to_do_it(asked, "dashboard", "en") == ""
