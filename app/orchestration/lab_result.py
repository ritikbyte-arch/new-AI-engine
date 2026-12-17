"""Values dictated for the lab test open on screen. Read by code: a result is never sent to a model.

The screen matches each name to its own observation rows, refuses approved reports and calculated rows, and the
user saves. Nothing here reads or writes HIS.
"""

import json
import re
import uuid

from app.agents.context import Turn

SCREEN, FORM_ID = "sample-result-entry", "labResultForm"
KEPT = "[lab values, not stored]"
_PART = re.compile(r",(?!\d{3}\b)|;|\n|\s+(?:aur|and|और)\s+", re.IGNORECASE)
_VALUE = r"[<>]?\s?-?\d+(?:\.\d+)?|positive|negative|non[- ]?reactive|reactive|nil|absent|present|trace"
_PAIR = re.compile(
    rf"^(?P<name>.*?[^\W\d_].*?)(?:\s*[:=]\s*|\s+(?:is\s+|hai\s+)?)(?P<value>{_VALUE})"
    r"(?:\s*(?:%|[a-zµ]+/[a-zµ0-9]+))?(?:\s+(?:karo|kar do|dalo|daal do|bharo|likho|hai))?\s*\.?$",
    re.IGNORECASE,
)
_NOT_VALUES = re.compile(r"(?i)\?|\b(kya|kyu|kyon|kaise|kab|matlab|normal|range|why|what|how|approve|save)\b")


def read(message: str) -> list[list[str]] | None:
    """[[name, value], ...] when the whole message is values, else None."""
    if _NOT_VALUES.search(message):
        return None
    pairs = []
    for part in (p.strip() for p in _PART.split(re.sub(r"(?<=\d),(?=\d{3}\b)", "", message))):
        if not part:
            continue
        found = _PAIR.match(part)
        if not found:
            return None
        value = found["value"]
        pairs.append([found["name"].strip(), value.capitalize() if value[0].isalpha() else value])
    return pairs or None


def apply(turn: Turn, route: str, pairs: list[list[str]]) -> str:
    """Puts the values on the open test and returns the reply, which never repeats one."""
    if not turn.can("labResult.create"):
        turn.scope = "no_permission"
        return "Aapke role mein lab result entry ka access nahi hai. Admin se baat karein."
    turn.command(
        type="patch_fields",
        form_id=FORM_ID,
        draft_id=uuid.uuid4().hex,
        version=1,
        mode="create",
        # the test the user was on when they said it: the screen refuses if another one is open by now
        values={"test": route.rstrip("/").rsplit("/", 1)[-1], "results": json.dumps(pairs, ensure_ascii=False)},
    )
    return (
        f"{len(pairs)} value(s) khuli hui test mein bhar raha hoon; jo naam nahi milega, screen batayegi. Har value "
        "check karke Save aap dabayein. Ye values AI model ko nahi bheji gayi."
    )
