"""Opening a screen from its name, in plain words and with typing mistakes, without a model.

"stock reciving ka page karo" must open Stock Receiving. A 3B model answered "cannot open it". Opening only moves the
user to a screen they already have in the menu; HIS enforces rights on every read and write the screen makes.
"""

import re
from dataclasses import dataclass
from difflib import get_close_matches
from typing import Annotated, Literal

from pydantic import BeforeValidator
from pydantic_ai import RunContext

from app.agents.context import Turn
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
    r"kitn\w*|list|report|sale|aaj|kal|mahin\w*|months?|haft\w*|weeks?)\b|\d"
)
_CUTOFF = 0.8
_MAX_WORDS = 7


def _has(word: str, tokens: list[str]) -> bool:
    return bool(get_close_matches(word, tokens, n=1, cutoff=_CUTOFF))


# off while training rows are recorded: the model must learn to call open_screen itself
ENABLED = True


def find(message: str) -> Screen | None:
    """The screen the message asks to open, or None for a question, a task or no screen name."""
    if not ENABLED:
        return None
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


# the only routes the model may open; a test keeps this list equal to SCREENS
ScreenName = Literal[
    "stock-receiving", "purchase-order", "purchase-request", "patient-registration",
    "ipd-admission", "ipd-billing", "opd-billing", "medicine-sales",
]


def _route(value: object) -> object:
    """The model may write "OPD-Billing" or "opd billing"; the allowlist still decides what opens."""
    return re.sub(r"[\s_]+", "-", value.strip().lower()) if isinstance(value, str) else value


async def open_screen(ctx: RunContext[Turn], screen: Annotated[ScreenName, BeforeValidator(_route)]) -> str:
    """Open one of these HIS screens when the user only wants to go there ("stock receiving kholo",
    "GRN ka page", "purchase order screen"). Use it for any screen except Vendor, Manufacturer, Rack and Item master
    (those have their own open_ tool). Do not use it to fill, change or save anything.

    Args:
        screen: the screen's route: stock-receiving (GRN, goods received), purchase-order, purchase-request
            (indent), patient-registration, ipd-admission, ipd-billing, opd-billing, medicine-sales.
    """
    shown = next((s for s in SCREENS if s.route == screen), None)
    if shown is None:  # the schema already limits this; the check keeps the allowlist in code too
        return ctx.deps.note("That screen cannot be opened from here.")
    ctx.deps.command(type="navigate", route=shown.route)
    return f"Opening {shown.title} (the app confirms when it is open)."
