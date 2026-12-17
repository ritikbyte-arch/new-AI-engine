"""Discharge: only the type, date and time. The summary, condition and advice are the doctor's own, on the screen."""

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
