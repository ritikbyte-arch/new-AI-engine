"""OPD billing: HIS matches doctor and service names, the screen loads the patient and prices them, the user saves.

The patient is named only by UHID, which is taken out of the message before the model sees it (see `hide_uhid`).
"""

import json
import re
import uuid

from pydantic_ai import RunContext

from app.agents.context import Turn
from app.agents.data_agent import NO_PERMISSION, language, not_filled
from app.orchestration.state import Bill
from app.responses import schemas as s
from app.tools.his_client import HisRejected

SCREEN, FORM_ID = "opd-billing", "opdBillingForm"
IPD_SCREEN, IPD_FORM_ID = "ipd-billing", "ipdBillingForm"
_UHID = re.compile(r"(?i)(\bu\.?h\.?i\.?d\b\s*(?:is\b|hai\b|no\b\.?|number\b|[:#-])?\s*)([A-Za-z0-9/-]*\d[A-Za-z0-9/-]*)")


def hide_uhid(message: str) -> tuple[str, str]:
    """The message without the patient's UHID, and the UHID."""
    found = _UHID.search(message)
    if not found:
        return message, ""
    return _UHID.sub(r"\1[UHID]", message), found[2]


async def draft_ipd_services(ctx: RunContext[Turn], services: list[str]) -> str:
    """Add services to the bill of the admitted patient open on the IPD Billing screen. The user presses Save.

    Never ask for or pass a patient name or number: the patient is the one already open.

    Args:
        services: the services/tests to add, in English.
    """
    turn = ctx.deps
    if not turn.can("ipdBilling.create"):
        return turn.note(NO_PERMISSION)
    try:
        draft = await turn.his.opd_bill({"services": [turn.masker.unmask(x) for x in services], "doctor": ""})
    except HisRejected as error:
        return turn.note(str(error))
    if draft["problems"]:
        return not_filled(turn, draft["problems"])
    lines = [x["name"] for x in draft["services"]]
    if not lines:
        return turn.note("No service was named. Ask which services to add.")
    turn.command(
        type="patch_fields",
        form_id=IPD_FORM_ID,
        draft_id=uuid.uuid4().hex,
        version=1,
        mode="create",
        values={"services": json.dumps(draft["services"], ensure_ascii=False)},
    )
    turn.show(s.Table(title="IPD services", columns=["Service"], rows=[[x] for x in lines], total=len(lines)))
    return turn.note(
        f"Being added to the open patient's IPD bill on screen, NOT saved: {', '.join(lines)}. Tell the user to check "
        "the patient, date, rate and doctor and press Save there. If no patient is open the screen will say so."
    )


_NEED_UHID = {
    "en": "the patient's UHID is needed. Write it like 'UHID 12345'.",
    "hinglish": "patient ka UHID chahiye. 'UHID 12345' likhkar bhejiye.",
    "hi": "मरीज़ का UHID चाहिए। 'UHID 12345' लिखकर भेजिए।",
}


async def draft_opd_bill(ctx: RunContext[Turn], services: list[str] | None = None, doctor: str = "") -> str:
    """Put an OPD bill on the OPD Billing screen for the user to check, take payment and Save.

    The patient is identified only by UHID, which the app reads itself ("[UHID]" in the message): never ask for or
    pass a patient name or number.

    Args:
        services: the FULL list of services/tests wanted on the bill, in English, repeating those already on it.
        doctor: the billing doctor's name if the user gave one.
    """
    turn = ctx.deps
    if not turn.can("opdBilling.create"):
        return turn.note(NO_PERMISSION)
    previous = turn.state.bill
    if not turn.uhid and not previous:
        # code writes this reply: a small model otherwise says the draft is on the screen
        return not_filled(turn, [_NEED_UHID[language(turn, turn.message)]])
    try:
        draft = await turn.his.opd_bill(
            {"services": [turn.masker.unmask(x) for x in services or []], "doctor": turn.masker.unmask(doctor)}
        )
    except HisRejected as error:
        return turn.note(str(error))
    if draft["problems"]:
        return not_filled(turn, draft["problems"])

    lines = [x["name"] for x in draft["services"]]
    current = Bill(
        draft_id=previous.draft_id if previous and not turn.uhid else uuid.uuid4().hex,
        version=previous.version + 1 if previous and not turn.uhid else 1,
        doctor=draft["doctorName"] or (previous.doctor if previous and not turn.uhid else ""),
        services=lines,
    )
    turn.state.bill = current
    turn.command(type="navigate", route=SCREEN)
    turn.command(
        type="patch_fields",
        form_id=FORM_ID,
        draft_id=current.draft_id,
        version=current.version,
        mode="create",
        values={
            "uhid": turn.uhid,
            "doctorId": str(draft["doctorId"] or ""),
            "services": json.dumps(draft["services"], ensure_ascii=False),
        },
    )
    if lines:
        turn.show(s.Table(title="OPD bill draft", columns=["Service"], rows=[[x] for x in lines], total=len(lines)))
    return turn.note(
        "The patient and services are being put on the OPD Billing screen, NOT saved and nothing is charged. "
        f"Services: {', '.join(lines) or 'none yet'}. Doctor: {current.doctor or 'not chosen (pick on the screen)'}. "
        "The screen shows the rates; services appear once a doctor is chosen, and are removed only on the screen. Tell the user to check the patient, services, amount and payment and press "
        "Save there."
    )
