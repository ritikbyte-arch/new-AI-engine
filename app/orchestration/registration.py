"""Patient registration from chat, without a model.

A patient's name and mobile number must not reach a cloud model, so this message is read by code, the values go
straight to the Patient Registration screen, and nothing of them is kept: not in the conversation state, the audit
log or the history. The user checks the screen and presses Save there.
"""

import re
import uuid

from app.agents.context import Turn
from app.orchestration.state import Registration

SCREEN, FORM_ID = "patient-registration", "patientRegistrationForm"
KEPT = "[patient registration details, not stored]"

_PATIENT = r"(?:patient|mareez|marij|मरीज़?|पेशेंट)"
_REGISTER = r"(?:regist\w*|रजिस्टर|पंजीकरण|रजिस्ट्रेशन)"
_INTENT = re.compile(rf"(?i){_REGISTER}|\bnaya {_PATIENT}|\bnew patient|नया (?:मरीज़?|पेशेंट)")
_COMMAND = re.compile(
    rf"(?i){_REGISTER}[\w\s]{{0,20}}?(?:karo|karna|karni|kar do|karein|करो|करना|करें|कर दो)"
    rf"|\bregister (?:a )?(?:new )?patient|\bnaya {_PATIENT}|\bnew patient|नया (?:मरीज़?|पेशेंट)"
)
_QUESTION = re.compile(r"(?i)\b(how|why|kaise|kyun|kyu|kitne|kitna|list|report|count|dikhao)\b|कैसे|क्यों|कितने")
_ASKING = re.compile(r"(?i)\?\s*$|\b(kya|zaroori|jaruri|required|mandatory|compulsory|optional)\b|ज़रूरी|जरूरी")
_OTHER = re.compile(r"(?i)\b(vendor|supplier|manufacturer|rack|po|purchase|grn|staff)\b|वेंडर|रैक")

_ADMITTING = re.compile(r"(?i)\badmit\w*|\badmission\b|\bbh?arti\b|\bbh?art[iy]\b|भर्ती|\bbed\b|\bward\b")

_NAME = re.compile(
    r"(?i)(?:\b(?:naam|name)\b|नाम)\s*(?:is\b|hai\b|:|-)?\s*(?:(mr|mrs|ms|miss|master|baby|dr)\b\.?\s*)?"
    r"([A-Za-z][A-Za-z.' ]{0,60}?)"
    r"(?=\s*(?:,|;|\n|$|\d|\bage\b|\bumar\b|\bumr\b|\bmale\b|\bfemale\b|\bmobile\b|\bphone\b|\bhai\b|\bkar))"
)
_ANY_NAME = re.compile(r"(?i)\b(?:naam|name)\b|नाम")
_AGE = re.compile(r"(?i)(?<!\d)(\d{1,3})\s*(?:saal|sal\b|years?|yrs?|साल|वर्ष)|(?:\bage\b|\bumar\b|\bumr\b|उम्र)\D{0,6}?(\d{1,3})(?!\d)")
_MOBILE = re.compile(r"(?<!\d)(?:\+?91[\s-]?)?([6-9]\d{4}[\s-]?\d{5})(?!\d)")
_FEMALE = re.compile(r"(?i)\bfemale\b|महिला")
_MALE = re.compile(r"(?i)\bmale\b|पुरुष")
_SMALL_TALK = re.compile(r"(?i)\b(karo|kar|do|hai|aur|and|sahi|galat|the|is|to|ko|ka|ki|bhi|please|change|update|badlo)\b|[^\w]+")


def _title_case(word: str) -> str:
    return word[:1].upper() + word[1:]


def _fields(message: str) -> dict[str, str]:
    found: dict[str, str] = {}
    if name := _NAME.search(message):
        words = [_title_case(w) for w in name[2].split()]
        if words:
            found["firstName"] = words[0]
            if len(words) > 1:
                found["lastName"] = words[-1]
            if len(words) > 2:
                found["middleName"] = " ".join(words[1:-1])
            if name[1]:
                found["title"] = name[1].lower()
    if (age := _AGE.search(message)) and 0 <= int(age[1] or age[2]) <= 130:
        found["ageYears"] = str(int(age[1] or age[2]))
    if _FEMALE.search(message):
        found["gender"] = "Female"
    elif _MALE.search(message):
        found["gender"] = "Male"
    if mobile := _MOBILE.search(message):
        found["mobile"] = re.sub(r"\D", "", mobile[1])
    return found


def _only_fields(message: str) -> bool:
    """A short correction such as "age 46 kar do": nothing is left once the values are taken out."""
    rest = message
    for pattern in (_NAME, _AGE, _MOBILE, _FEMALE, _MALE, _SMALL_TALK):
        rest = pattern.sub(" ", rest)
    return len(rest.split()) <= 1


def read(message: str, active: bool) -> dict[str, str] | None:
    """The fields to put on the screen ({} = only open it); None = not for us, the model may see the message."""
    if _OTHER.search(message) or _ADMITTING.search(message):
        return None  # "naya patient admit karna hai" is an admission, not a registration
    fields = _fields(message)
    # "is middle name required?" is a question, not a patient called "required"; a number or age makes it data
    if _ASKING.search(message) and not fields.keys() & {"mobile", "ageYears"}:
        return None
    if _INTENT.search(message):
        if _QUESTION.search(message) and not fields:
            return None
        return fields if fields or _COMMAND.search(message) else None
    # straight after a registration, a name or number is the patient's: it never goes to a model
    if active and (_ANY_NAME.search(message) or _MOBILE.search(message) or (fields and _only_fields(message))):
        return fields
    return None


def apply(turn: Turn, message: str, fields: dict[str, str]) -> str:
    """Puts the fields on the screen and returns the reply, which never repeats a value."""
    if not turn.can("patientRegistration.create"):
        turn.scope = "no_permission"
        return "Aapke role mein patient registration ka access nahi hai. Admin se baat karein."
    previous = turn.state.registration
    current = Registration(
        draft_id=previous.draft_id if previous else uuid.uuid4().hex,
        version=previous.version + 1 if previous else 1,
    )
    turn.state.registration = current
    turn.command(type="navigate", route=SCREEN)
    if fields:
        turn.command(type="patch_fields", form_id=FORM_ID, draft_id=current.draft_id, version=current.version,
                     mode="create", values=fields)
    name_missed = _ANY_NAME.search(message) and "firstName" not in fields
    reply = (
        "Patient Registration screen par jo aapne bataya wo bhar diya hai. Pehle Search Old Patient se duplicate "
        "check karein, baaki details bharein aur Save dabayein."
        if fields
        else "Patient Registration khol diya hai. Aise likhein: naam Ramesh Kumar, 45 saal, male, mobile 10 digit."
    )
    if name_missed:
        reply += " Naam samajh nahi aaya: English letters mein likhein, jaise 'naam Ramesh Kumar'."
    if fields.get("gender") == "Female" and "title" not in fields:
        reply += " Title (Mrs. ya Miss.) aap chunein."
    return reply + " Ye details AI model ko nahi bheji gayi."
