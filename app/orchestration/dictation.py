"""A radiologist's own words for the report open on screen. Placed by code: none of it is sent to a model.

Nothing is rewritten, summarised or added. The screen appends the text to the open report and the doctor saves.
"""

import re
import uuid

from app.agents.context import Turn

SCREEN, FORM_ID = "sample-result-entry/radiology/", "radiologyReportForm"
KEPT = "[radiology dictation, not stored]"
# an instruction that is not part of the report, then a heading that is
_COMMAND = re.compile(
    r"^\s*(?:(?:report|रिपोर्ट)\s*(?:(?:mein|me|में)\s+)?(?:likho|likh do|type|dalo|likhiye|लिखो)\s*[:-]?"
    r"|(?:report|रिपोर्ट|dictate|likho)\s*:)\s*",
    re.IGNORECASE,
)
_HEADING = re.compile(r"^\s*(?:findings?|impression|technique|conclusion|advice)\s*:", re.IGNORECASE)
_QUESTION = re.compile(r"(?i)\?|\b(kya|kyu|kyon|kaise|kaha|kahan|kab|how|why|what|where|help)\b|कैसे|क्या|क्यों")
LONG = 10  # words: longer unmarked statements on this screen are most likely dictation


def read(message: str) -> str | None:
    """The text to put in the report, "" for unmarked dictation that must not leave, or None for anything else."""
    if found := _COMMAND.match(message):
        return message[found.end() :].strip()
    if _HEADING.match(message):
        return message.strip()
    if len(message.split()) >= LONG and not _QUESTION.search(message):
        return ""
    return None


def apply(turn: Turn, route: str, text: str) -> str:
    """Puts the text on the open report and returns the reply, which never repeats it."""
    if not turn.can("radiologyReport.create"):
        turn.scope = "no_permission"
        return "Aapke role mein radiology report entry ka access nahi hai. Admin se baat karein."
    if not text:
        return (
            "Report mein likhne ke liye message 'report:' se shuru karein. Maine ye text kahin nahi bheja."
        )
    turn.command(
        type="patch_fields",
        form_id=FORM_ID,
        draft_id=uuid.uuid4().hex,
        version=1,
        mode="create",
        # the test open when it was said: the screen refuses if another one is open by now
        values={"test": route.rstrip("/").rsplit("/", 1)[-1], "text": text},
    )
    return (
        "Aapke shabd khuli hui report mein jaise ke taise jod raha hoon. Padh kar Save aap karein. "
        "Ye text AI model ko nahi bheja gaya."
    )
