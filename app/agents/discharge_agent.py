"""Discharge: only the type, date and time. The summary, condition and advice are the doctor's own, on the screen."""

import re
import uuid
from datetime import date as Date
from datetime import datetime, timedelta
from typing import Literal

from pydantic_ai import RunContext

from app.agents.context import Turn
from app.agents.data_agent import NO_PERMISSION
from app.responses import schemas as s

SCREEN, FORM_ID = "ipd-billing", "ipdDischargeForm"
TYPES = {"normal": "Normal", "lama_dama": "LAMA / DAMA", "referral": "Referral", "absconded": "Absconded",
         "death": "Death"}


def _day(text: str) -> str:
    """YYYY-MM-DD for "today", "yesterday" or an ISO date; "" when none was given."""
    text = text.strip().lower()
    if not text:
        return ""
    if text in ("today", "yesterday"):
        return (datetime.now().date() - timedelta(days=text == "yesterday")).isoformat()
    return Date.fromisoformat(text).isoformat()


async def draft_discharge(
    ctx: RunContext[Turn],
    discharge_type: Literal["normal", "lama_dama", "referral", "absconded", "death"],
    date: str = "",
    time: str = "",
) -> str:
    """Choose discharge type, date and time for the patient open on the Discharge Process tab. The user saves.

    Call it at once when the user names a discharge type: the date and time are optional, so do not ask for them or
    whether the steps are complete (the screen checks that).
    Never write or suggest a discharge summary, condition, diagnosis, medicine or advice.

    Args:
        discharge_type: only what the user said; ask if they did not say.
        date: "today", "yesterday" or YYYY-MM-DD; empty if not said.
        time: 24-hour HH:MM; empty if not said.
    """
    turn = ctx.deps
    if not turn.can("ipdDischarge.fill"):
        return turn.note(NO_PERMISSION)
    try:
        day = _day(date)
        clock = datetime.strptime(time.strip(), "%H:%M").strftime("%I:%M %p").lstrip("0") if time.strip() else ""
    except ValueError:
        return turn.note("Nothing was put on the screen. Ask the user for the discharge date and time again.")
    values = {"type": discharge_type, **({"date": day} if day else {}), **({"time": clock} if clock else {})}
    turn.command(
        type="patch_fields", form_id=FORM_ID, draft_id=uuid.uuid4().hex, version=1, mode="create", values=values
    )
    rows = [["Discharge type", TYPES[discharge_type]], ["Date", day or "today"], ["Time", clock or "now"]]
    turn.show(s.Table(title="Discharge", columns=["Field", "Value"], rows=rows, total=len(rows)))
    return turn.note(
        f"Being chosen on the open patient's Discharge Process tab, NOT saved and nobody is discharged: {rows}. "
        "You do not know yet whether the screen accepted it: say you are trying to set it, never that it is done. "
        "The doctor fills the discharge details there and saves."
    )


_WHERE = {
    "en": "Open IPD Billing, open that patient and go to the Discharge Process tab, then tell me the type "
          "(normal, LAMA, referral...) and I will fill it. You press Save.",
    "hinglish": "IPD Billing kholkar us patient ko kholiye aur Discharge Process tab par aaiye, phir discharge type "
                "(normal, LAMA, referral...) bataiye, main bhar dunga. Save aap dabayenge.",
    "hi": "आईपीडी बिलिंग खोलकर उस मरीज़ को खोलिए और Discharge Process टैब पर आइए, फिर discharge का प्रकार "
          "(normal, LAMA, referral...) बताइए, मैं भर दूँगा। Save आप दबाएँगे।",
}
_DISCHARGE = re.compile(r"\bdischarge(?![a-z])|डिस्चार्ज", re.IGNORECASE)
ASKING_HOW = re.compile(r"\b(kaise|kese|how|what|kya|steps?)\b|कैसे|क्या", re.IGNORECASE)
# "aaj kitne admission hue", "bharti mareezon ki list dikhao": a report, not a request to admit or discharge someone
_COUNTING = re.compile(
    r"\bhow many\b|\bki?t+n\w*|\bk(?:au|o|ou)n\b|\blist\b|\bshow\b|\bdi?kh?a+\w*|\breport\b|कितन|कौन|सूची|लिस्ट|दिखा|रिपोर्ट", re.IGNORECASE)
_SCREEN_ASKED = re.compile(r"\bscreen\b|\bform\b|स्क्रीन|फ़ॉर्म|फॉर्म", re.IGNORECASE)


def asks_for_a_list(message: str) -> bool:
    """A count or a list is asked for: the report tool answers it, no screen opens."""
    return bool(_COUNTING.search(message)) and not _SCREEN_ASKED.search(message)


def where_to_do_it(message: str, route: str, language: str) -> str:
    """Words for a discharge asked anywhere but the patient's Discharge tab; "" when this is not that."""
    if route.split("/")[0] == SCREEN or not _DISCHARGE.search(message) or ASKING_HOW.search(message) or asks_for_a_list(message):
        return ""
    return _WHERE[language]
