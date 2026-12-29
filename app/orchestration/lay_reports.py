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
_SALE = re.compile(r"(?i)\bbik(ri|ree|hi|i|a|e|ti|ta)\b|\bbech\w*|\bsales?\b|बिक्री|बिकी|बिका|बेच")
_ADMITTED = re.compile(r"(?i)\b(kitn\w*|how many)\b.*\b(admit\w*|bharti|bhart\w*)\b|\b(admit\w*|bharti)\b.*\b(kitn\w*|how many)\b")
_BEDS_FREE = re.compile(r"(?i)\bkhali\b.*\bbeds?\b|\bbeds?\b.*\b(khali|free|available|vacant|empty)\b|\b(free|available|vacant|empty)\b.*\bbeds?\b")
_BED_ACTION = re.compile(r"(?i)\bbeds?\s*(no\.?\s*)?\d|\b(karna|karne|kar do|karo|shift\w*|badal\w*|transfer\w*|chahiye|documents?)\b")
_DETAIL = re.compile(r"(?i)credit|period|gst\w*|phone|number|licen[cs]e|email|address|city|short\s*code|\bcode\b|\bdin\b|contact")
_PO = re.compile(r"(?i)\bpo\b|purchase\s+orders?")
_LAST_WEEK = re.compile(r"(?i)pichh?le\s+hafte|last\s+week|पिछले\s+हफ्ते")
_COUNTING = re.compile(r"(?i)\bkitn\w*|how\s+many|\bcount\b|\btotal\b")
_PO_ACTION = re.compile(r"(?i)banao|bana\s+do|karo|kar\s+do|approve|delete|cancel|hata")
_COLLECTION = re.compile(r"(?i)paisa|collection|kamai|income|कलेक्शन")
_PATIENTS_TODAY = re.compile(r"(?i)\b(kitne|how many)\b.*\bpatients?\b|\bpatients?\b.*\b(kitne|aaye|aaya|how many)\b")
_LEFT = re.compile(r"(?i)\bkitn[aie]\s+(?:bach\w+|stock)|\bstock\s+kitn[aie]|\bkitn[aie]\s+hai\b")
# with a strength it can only be an item: "ICU ka stock dikhao" and "department wise stock" stay with the model
_STOCK_OF = re.compile(r"(?i)(?<=\s)k[aei]\s+stock\s+(?:bata\w*|dikha\w*)")
_PLACE = re.compile(r"(?i)\b(?:rack|bed|ward|room|wise|department|vendor)\b")
_TODAY = re.compile(r"(?i)\b(aaj|aj|aajj)\b|\btoday\b|आज")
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
    if _LAST_WEEK.search(message) and _PO.search(message) and _COUNTING.search(message) and not _PO_ACTION.search(message):
        return Report("purchaseOrder", from_date="last week")
    if _ACTION.search(message) or _CLINICAL.search(message) and not _LEFT.search(message):
        return None
    if _EXPIRY.search(message):
        return _NO_EXPIRY[language]
    if _COLLECTION.search(message) and _YESTERDAY.search(message) and not _TODAY.search(message):
        return _ONLY_TODAY[language]
    if _COLLECTION.search(message) and not _YESTERDAY.search(message) and not _DETAIL.search(message):
        return Report("todayActivity")
    if _SALE.search(message):
        if _TODAY.search(message):
            return Report("pharmacySale", from_date="today", to_date="today")
        if _YESTERDAY.search(message):
            return Report("pharmacySale", from_date="yesterday", to_date="yesterday")
        return None
    if not _BED_ACTION.search(message):
        if _BEDS_FREE.search(message):
            return Report("availableBeds")
        if _ADMITTED.search(message):
            return Report("admittedPatient")
    if _LOW.search(message) and _ASKING.search(message):
        return Report("lowStock")
    if (left := _LEFT.search(message)) and not _DETAIL.search(message) and not re.search(r"(?i)patient|bed|paisa|ward", message):
        if item := _item(message, left):
            return Report("itemStock", [Filter(field="item", op="contains", value=item)])
        return None
    if (asked := _STOCK_OF.search(message)) and not _PLACE.search(message) and re.search(r"\d", item := _item(message, asked)):
        return Report("itemStock", [Filter(field="item", op="contains", value=item)])
    if _TODAY.search(message) and _PATIENTS_TODAY.search(message) and not re.search(r"(?i)admit|bharti|bhart|discharge|regist", message):
        return Report("todayActivity")
    return None
