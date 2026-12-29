"""IPD admission: HIS matches doctor, room type and bed; the screen fills them; the user picks the patient and saves."""

import re
import uuid
from typing import Any

from pydantic_ai import RunContext

from app.agents.context import Turn
from app.agents.data_agent import NO_PERMISSION, language, not_filled
from app.agents.discharge_agent import ASKING_HOW, asks_for_a_list
from app.responses import schemas as s
from app.tools.his_client import HisRejected

SCREEN, FORM_ID = "ipd-admission", "ipdAdmissionForm"

_ADMIT = re.compile(r"\b(admit|admission|bh?arti)\b|भर्ती", re.IGNORECASE)
_DETAIL = re.compile(
    r"\b(dr|doctor|ward|room|bed|icu|nicu|deluxe|general|private|semi|suite|vip|twin|single)\b|डॉक्टर|वार्ड|कमरा|बेड",
    re.IGNORECASE,
)
_TITLE = re.compile(r"\b(?:doctor|dr)\.?\s+(?:sahab|saab|sahib|ji|sir|madam|mam)\b", re.IGNORECASE)
_OPENED = {
    "en": "I opened IPD Admission. Choose the patient there, then tell me the doctor, room type and bed and I will fill them. You press Save.",
    "hinglish": "IPD Admission screen khol di hai. Wahan patient chuniye, phir doctor, room type aur bed bataiye, main bhar dunga. Save aap dabayenge.",
    "hi": "IPD Admission स्क्रीन खोल दी है। वहाँ मरीज़ चुनिए, फिर डॉक्टर, रूम टाइप और बेड बताइए, मैं भर दूँगा। Save आप दबाइए।",
}


def open_if_no_details(turn: Turn, route: str, lang: str) -> str:
    """"Patient ko admit karo" with no doctor, room or bed: open the screen and ask. "" when this is not that message."""
    message = _TITLE.sub("", turn.message)  # "doctor sahab ko" is how people address, not which doctor
    if (
        route.split("/")[0] == SCREEN
        or not turn.can("ipdAdmission.create")
        or not _ADMIT.search(message)
        or _DETAIL.search(message)
        or ASKING_HOW.search(message)
        or asks_for_a_list(message)
    ):
        return ""
    turn.command(type="navigate", route=SCREEN)
    return _OPENED[lang]

# written here because a small model turns HIS's "Which room type is X?" into "what is an X room?"
_NO_ROOM = {
    "en": 'There is no "{asked}" room type. Available: {rooms}. Which one should I use?',
    "hinglish": '"{asked}" naam ka room type nahi hai. Ye hain: {rooms}. Kaunsa chahiye?',
    "hi": '"{asked}" नाम का कोई रूम टाइप नहीं है। ये हैं: {rooms}। कौन सा चाहिए?',
}
_SEVERAL_ROOMS = {
    "en": '"{asked}" matches more than one room type: {rooms}. Which one should I use?',
    "hinglish": '"{asked}" se ek se zyada room type milte hain: {rooms}. Kaunsa chahiye?',
    "hi": '"{asked}" से एक से ज़्यादा रूम टाइप मिलते हैं: {rooms}। कौन सा चाहिए?',
}
# the typed name is a ward (DELUXE WARD), which HIS keeps inside a room type
_WARD = {
    "en": '"{asked}" is a ward name, not a room type. Its free beds are in: {rooms}. Which room type should I use?',
    "hinglish": '"{asked}" ek ward ka naam hai, room type nahi. Iske khali bed yahan hain: {rooms}. Kaunsa room type chahiye?',
    "hi": '"{asked}" वार्ड का नाम है, रूम टाइप नहीं। इसके खाली बेड यहाँ हैं: {rooms}। कौन सा रूम टाइप चाहिए?',
}
_FREE = {"en": "free", "hinglish": "khali", "hi": "खाली"}


def _room_question(turn: Turn, asked: str, draft: dict[str, Any]) -> str:
    lang = language(turn, turn.message)
    rooms = ", ".join(
        f"{room['name']}{' - ' + room['ward'] if room.get('ward') else ''} ({room['free']} {_FREE[lang]})"
        for room in draft["roomChoices"]
    )
    template = _WARD if draft.get("wardMatch") else _NO_ROOM if draft.get("roomUnknown") else _SEVERAL_ROOMS
    return template[lang].format(asked=asked.strip(), rooms=rooms)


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
    if draft.get("roomChoices") and len(draft["problems"]) == 1:  # only the room: say it ourselves
        turn.fixed_text = _room_question(turn, room_type, draft)
    if draft["problems"]:
        if turn.fixed_text:  # the room question above already says it
            return turn.note("Nothing was put on the screen. Ask the user: " + " | ".join(draft["problems"]))
        return not_filled(turn, draft["problems"])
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
