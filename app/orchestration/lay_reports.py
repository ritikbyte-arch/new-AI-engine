"""Plain staff questions that one hospital report answers, handled by code instead of a small model.

A doctor, nurse or pharmacist writes "kaun si dawai khatam hone wali hai" or "dolo ki goli kitni bachi hai". A 3B model
refuses these, or takes "goli" for a prescription question. The report is read-only and permission-checked in
run_report, so the code can run it directly. What no report can answer (expiry, yesterday's collection) gets an honest
fixed reply instead of the nearest wrong report.
"""

import re
from dataclasses import dataclass, field

from app.agents.report_agent import Filter

# a message that asks the software to do something is not a report question
_ACTION = re.compile(
    r"(?i)\b(po|pr|grn|order|hata\w*|remove|mangw\w*|mangv\w*|banao|bana do|karo|kar do|add|receive|recieve|entry|bil|bill|"
    r"batch|mrp|rate|invoice|challan|inv[-\s]?\w*\d)\b"
)
_CLINICAL = re.compile(r"(?i)\b(bukhar|dard|likhun|likhna|dose|khuraak|diagnos\w*)\b")
_NOT_AN_ITEM = frozenset(
    ["ki", "ka", "ke", "ko", "goli", "tablet", "tab", "dawai", "dawa", "syrup", "injection", "capsule", "hai", "hain", "mein", "me", "ye", "wo", "aaj", "abhi", "store", "pharmacy", "medical", "mujhe", "batao", "bataiye", "bata", "dikhao", "please", "kya", "kitni", "kitna", "kitne", "stock", "sab", "total"]
)

_LOW = re.compile(r"(?i)re-?order|nichh?e|khatam|kam\s+pad|kam\s+ho|dawai\s+kam|dawa\s+kam|stock\s+kam|low\s+stock|shortage|out of stock")
_ASKING = re.compile(r"(?i)\b(kon|kaun|kaunsi|konsi|kaun si|kya|kitn\w*|dikhao|batao|bataiye|list|which|show|what)\b")
_EXPIRY = re.compile(r"(?i)\bexpir\w*|date\s+nikal|date\s+nikl|expire\s+ho")
_SALE = re.compile(r"(?i)\bbikri\b|\bsales?\b|बिक्री")
_COLLECTION = re.compile(r"(?i)paisa|collection|kamai|income|कलेक्शन")
_PATIENTS_TODAY = re.compile(r"(?i)\b(kitne|how many)\b.*\bpatients?\b|\bpatients?\b.*\b(kitne|aaye|aaya|how many)\b")
_LEFT = re.compile(r"(?i)\bkitn[aie]\s+(?:bach\w+|stock)|\bstock\s+kitn[aie]|\bkitn[aie]\s+hai\b")
_TODAY = re.compile(r"(?i)\baaj\b|\btoday\b|आज")
_YESTERDAY = re.compile(r"(?i)\bkal\b|\byesterday\b|कल")

_NO_EXPIRY = {
    "en": "I have no expiry report, so I cannot list medicines by expiry date.",
    "hinglish": "Expiry ki report mere paas nahi hai, isliye main expiry ke hisaab se dawai ki list nahi de sakta.",
    "hi": "एक्सपायरी की रिपोर्ट मेरे पास नहीं है, इसलिए मैं एक्सपायरी के हिसाब से दवाइयों की सूची नहीं दे सकता।",
}
_ONLY_TODAY = {
    "en": "I can show today's collection only (aaj ka), not yesterday's.",
    "hinglish": "Main sirf aaj ka collection dikha sakta hoon (aaj ka), kal ka nahi.",
    "hi": "मैं सिर्फ आज का कलेक्शन दिखा सकता हूँ (aaj ka), कल का नहीं।",
}


@dataclass(frozen=True)
class Report:
    dataset: str
    filters: list[Filter] = field(default_factory=list)
    from_date: str = ""
    to_date: str = ""


def _item(message: str, left: re.Match[str]) -> str:
    words = [w for w in re.findall(r"[\w\-.]+", message[: left.start()]) if w.lower() not in _NOT_AN_ITEM]
    return " ".join(words[-2:])


# off while training rows are recorded: the model must still learn to call these reports itself
ENABLED = True


def match(message: str, language: str = "hinglish") -> Report | str | None:
    """A report to run, a fixed reply, or None when the model should answer."""
    if not ENABLED:
        return None
    if _ACTION.search(message) or _CLINICAL.search(message) and not _LEFT.search(message):
        return None
    if _EXPIRY.search(message):
        return _NO_EXPIRY[language]
    if _COLLECTION.search(message) and _YESTERDAY.search(message) and not _TODAY.search(message):
        return _ONLY_TODAY[language]
    if _SALE.search(message):
        if _TODAY.search(message):
            return Report("pharmacySale", from_date="today", to_date="today")
        if _YESTERDAY.search(message):
            return Report("pharmacySale", from_date="yesterday", to_date="yesterday")
        return None
    if _LOW.search(message) and _ASKING.search(message):
        return Report("lowStock")
    if (left := _LEFT.search(message)) and not re.search(r"(?i)patient|bed|paisa|ward", message):
        if item := _item(message, left):
            return Report("itemStock", [Filter(field="item", op="contains", value=item)])
        return None
    if _TODAY.search(message) and _PATIENTS_TODAY.search(message) and not re.search(r"(?i)admit|bharti|bhart|discharge|regist", message):
        return Report("todayActivity")
    return None
