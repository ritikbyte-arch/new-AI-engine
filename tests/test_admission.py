"""Admission by chat: HIS resolves the doctor, room and bed; the screen fills them; the user picks the patient."""

import json

from app.orchestration.orchestrator import Orchestrator, Request
from tests.conftest import Script, identity
from tests.fake_his import FakeHis

CAPS = frozenset({"ipdAdmission.create"})
ADMIT = ("draft_admission", {"doctor": "Sharma", "room_type": "deluxe", "bed": "24"})


async def test_admission_fills_doctor_room_and_bed_and_names_no_patient(
    engine: Orchestrator, script: Script, his: FakeHis
) -> None:
    script.steps = [[ADMIT], "Bhar diya. Patient chun kar Save dabaiye."]

    reply = await engine.handle(identity(CAPS), Request("Dr Sharma, deluxe bed 24 me admit karo"))

    assert [c.type for c in reply.commands] == ["navigate", "patch_fields"]
    assert reply.commands[0].route == "ipd-admission"
    patch = reply.commands[1]
    assert patch.form_id == "ipdAdmissionForm"
    assert patch.values == {"doctorId": "9", "roomTypeId": "3", "bedId": "24"}
    assert his.prepared == []
    sent = json.loads(his.bodies["ipd/admissionDraft"])
    assert sent == {"doctor": "Sharma", "roomType": "deluxe", "bed": "24"}


async def test_an_unclear_bed_fills_nothing(engine: Orchestrator, script: Script, his: FakeHis) -> None:
    his.admission_problems = ["Which bed is \"2\"? GENERAL/A/2, GENERAL/B/2"]
    script.steps = [[ADMIT], "Kaun sa bed?"]

    reply = await engine.handle(identity(CAPS), Request("bed 2 me admit karo"))

    assert reply.commands == []


async def test_admission_needs_the_admission_right(engine: Orchestrator, script: Script, his: FakeHis) -> None:
    script.steps = ["Access nahi hai."]

    reply = await engine.handle(identity(), Request("admit karo"))

    assert reply.commands == [] and "ipd/admissionDraft" not in his.calls
