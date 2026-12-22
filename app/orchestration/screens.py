"""Opening a screen from its name, in plain words and with typing mistakes, without a model.

"stock reciving ka page karo" must open Stock Receiving. A 3B model answered "cannot open it". Opening only moves the
user to a screen they already have in the menu; HIS enforces rights on every read and write the screen makes.
"""

import re
from dataclasses import dataclass
from difflib import get_close_matches

from app.forms.matching import normalise


@dataclass(frozen=True)
class Screen:
    route: str
    title: str
    words: tuple[str, ...]  # every one of these must appear (a typo is allowed)
    alternative: tuple[str, ...] = ()  # or just this one word, if it is enough on its own


SCREENS = (
    Screen("stock-receiving", "Stock Receiving (GRN)", ("stock", "receiving"), ("grn",)),
    Screen("purchase-order", "Purchase Order", ("purchase", "order")),
    Screen("purchase-request", "Purchase Request", ("purchase", "request"), ("indent",)),
    Screen("patient-registration", "Patient Registration", ("patient", "registration")),
    Screen("ipd-admission", "IPD Admission", ("admission",), ("ipd", "admission")),
    Screen("ipd-billing", "IPD Billing", ("ipd", "billing")),
    Screen("opd-billing", "OPD Billing", ("opd", "billing")),
    Screen("medicine-sales", "Medicine Sales", ("medicine", "sales")),
)
_OPEN = re.compile(r"(?i)\b(open|khol\w*|kholo|dikhao|dikha|page|screen|jao|chalo)\b|खोल")
_TASK = re.compile(
    r"(?i)\b(kaise|how|kya|kyun|why|banao|bana|add|receive|recieve|bil|bill|batch|mrp|rate|invoice|challan|inv[-\s]?\w*\d|"
    r"kitn\w*|list|report|sale|aaj|kal)\b|\d"
)
_CUTOFF = 0.8
_MAX_WORDS = 7


def _has(word: str, tokens: list[str]) -> bool:
    return bool(get_close_matches(word, tokens, n=1, cutoff=_CUTOFF))


def find(message: str) -> Screen | None:
    """The screen the message asks to open, or None for a question, a task or no screen name."""
    text = normalise(message)
    tokens = re.findall(r"[a-z]+", text)
    if not tokens or len(tokens) > _MAX_WORDS or not _OPEN.search(message) or _TASK.search(message):
        return None
    for screen in SCREENS:
        if all(_has(word, tokens) for word in screen.words) or (screen.alternative and all(
            _has(word, tokens) for word in screen.alternative
        )):
            return screen
    return None
