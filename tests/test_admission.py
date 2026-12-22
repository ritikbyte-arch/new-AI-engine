"""Admission by chat: HIS resolves the doctor, room and bed; the screen fills them; the user picks the patient."""

import json

import pytest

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


@pytest.mark.parametrize(
    ("asked", "unknown", "starts"),
    [
        ("deluxe room me admit karo", True, '"deluxe" naam ka room type nahi hai.'),
        ("admit in deluxe room", True, 'There is no "deluxe" room type.'),
        ("डीलक्स वार्ड में भर्ती करो", True, '"deluxe" नाम का कोई रूम टाइप नहीं है।'),
        ("deluxe room me admit karo", False, '"deluxe" se ek se zyada room type milte hain:'),
    ],
)
async def test_an_unresolved_room_type_is_answered_by_the_server_with_the_real_choices(
    engine: Orchestrator, script: Script, his: FakeHis, asked: str, unknown: bool, starts: str
) -> None:
    his.admission_problems = ['Which room type is "deluxe"? GENERAL (1 free), PRIVATE WARD (0 free)']
    his.admission_rooms = {
        "roomUnknown": unknown,
        "roomChoices": [{"name": "GENERAL", "free": 1}, {"name": "PRIVATE WARD", "free": 0}],
    }
    script.steps = [[ADMIT], "Deluxe room type kya hota hai?"]

    reply = await engine.handle(identity(CAPS), Request(asked))

    assert reply.text.startswith(starts)
    assert "GENERAL (1" in reply.text and "PRIVATE WARD (0" in reply.text
    assert reply.commands == []


@pytest.mark.parametrize(
    ("asked", "starts"),
    [
        ("deluxe room me admit karo", '"deluxe" ek ward ka naam hai, room type nahi.'),
        ("admit in deluxe room", '"deluxe" is a ward name, not a room type.'),
        ("डीलक्स वार्ड में भर्ती करो", '"deluxe" वार्ड का नाम है, रूम टाइप नहीं।'),
    ],
)
async def test_a_ward_name_is_explained_with_the_room_type_that_holds_it(
    engine: Orchestrator, script: Script, his: FakeHis, asked: str, starts: str
) -> None:
    his.admission_problems = ['Which room type is "deluxe"? GENERAL (1 free)']
    his.admission_rooms = {
        "roomUnknown": False,
        "wardMatch": True,
        "roomChoices": [{"name": "GENERAL", "free": 1, "ward": "DELUXE WARD/General"}],
    }
    script.steps = [[ADMIT], "Deluxe room type kya hota hai?"]

    reply = await engine.handle(identity(CAPS), Request(asked))

    assert reply.text.startswith(starts)
    assert "GENERAL" in reply.text and "DELUXE WARD/General" in reply.text and "1" in reply.text
    assert reply.commands == []
