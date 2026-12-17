"""IPD admission: HIS matches doctor, room type and bed; the screen fills them; the user picks the patient and saves."""

import uuid

from pydantic_ai import RunContext

from app.agents.context import Turn
from app.agents.data_agent import NO_PERMISSION
from app.responses import schemas as s
from app.tools.his_client import HisRejected

SCREEN, FORM_ID = "ipd-admission", "ipdAdmissionForm"


async def draft_admission(ctx: RunContext[Turn], doctor: str = "", room_type: str = "", bed: str = "") -> str:
    """Fill the doctor, room type and bed on the IPD Admission screen. The user picks the patient and presses Save.

    Never ask for or pass a patient's or attendant's name or number. Pass only what the user said.

    Args:
        doctor: the primary (admitting) doctor's name.
        room_type: the room or ward type, e.g. "general", "deluxe", "ICU".
        bed: the bed number or bed name; needs room_type.
    """
    turn = ctx.deps
    if not turn.can("ipdAdmission.create"):
        return turn.note(NO_PERMISSION)
    try:
        draft = await turn.his.admission(
            {"doctor": turn.masker.unmask(doctor), "roomType": room_type, "bed": bed}
        )
    except HisRejected as error:
        return turn.note(str(error))
    if draft["problems"]:
        return turn.note("Nothing was put on the screen. Ask the user: " + " | ".join(draft["problems"]))
    turn.command(type="navigate", route=SCREEN)
    values = {key: str(draft[key]) for key in ("doctorId", "roomTypeId", "bedId") if draft[key]}
    if not values:
        return turn.note("The admission screen is open. Ask for the doctor, room type and bed.")
    turn.command(
        type="patch_fields", form_id=FORM_ID, draft_id=uuid.uuid4().hex, version=1, mode="create", values=values
    )
    filled = [
        (label, draft[key])
        for label, key in (("Primary doctor", "doctorName"), ("Room type", "roomType"), ("Bed", "bed"))
        if draft[key]
    ]
    turn.show(s.Table(title="Admission draft", columns=["Field", "Value"], rows=[list(x) for x in filled], total=len(filled)))
    return turn.note(
        "Being filled on the IPD Admission screen, NOT saved and nobody is admitted yet: "
        + ", ".join(f"{label} {value}" for label, value in filled)
        + ". Tell the user to choose the patient by UHID on that screen, check billing type, corporate and bed, "
        "fill the rest and press Save there."
    )
