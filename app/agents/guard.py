"""Guard: deterministic checks on scope and output. No LLM."""

import re
from typing import Literal

from pydantic_ai import RunContext

from app.agents.context import Turn
from app.responses import schemas as s

_REFUSALS: dict[str, dict[str, str]] = {
    "off_topic": {
        "en": "I can only help with this hospital software.",
        "hinglish": "Main sirf is hospital software ke kaam mein madad kar sakta hoon.",
        "hi": "मैं सिर्फ़ इस अस्पताल सॉफ़्टवेयर के काम में मदद कर सकता हूँ।",
    },
    "clinical": {
        "en": "I can't advise on diagnosis, medicines or dose. Please ask the treating doctor.",
        "hinglish": "Diagnosis, dawa ya dose ki salah main nahi de sakta. Treating doctor se poochhiye.",
        "hi": "बीमारी, दवा या खुराक की सलाह मैं नहीं दे सकता। कृपया इलाज करने वाले डॉक्टर से पूछें।",
    },
    "no_permission": {
        "en": "Your role does not have permission for this. Please ask your administrator.",
        "hinglish": "Aapke role mein iski permission nahi hai. Admin se baat karein.",
        "hi": "आपके रोल में इसकी अनुमति नहीं है। कृपया अपने एडमिन से बात करें।",
    },
    "not_in_software": {
        "en": "This feature is not in our software yet.",
        "hinglish": "Ye feature hamare software mein abhi nahi hai.",
        "hi": "यह सुविधा अभी हमारे सॉफ़्टवेयर में नहीं है।",
    },
}
SUGGESTIONS = {
    "en": ["Show vendor list", "Add a new vendor", "How do I edit a vendor?"],
    "hinglish": ["Vendor list dikhao", "Naya vendor add karo", "Vendor edit kaise karte hain?"],
    "hi": ["वेंडर की सूची दिखाओ", "नया वेंडर जोड़ो", "वेंडर कैसे बदलें?"],
}


async def decline(
    ctx: RunContext[Turn],
    kind: Literal["off_topic", "clinical", "not_in_software", "no_permission"],
    language: Literal["en", "hinglish", "hi"],
) -> str:
    """Refuse a request that is outside this software, or that the user's role may not do.

    Args:
        kind: "off_topic" (cricket, politics, chit-chat), "clinical" (diagnosis/dose/treatment advice),
            "not_in_software" (a hospital-software feature that does not exist at all), or
            "no_permission" (the context says the user lacks the right for what they asked: always call this
            instead of only saying so).
        language: the user's language.
    """
    turn = ctx.deps
    turn.scope = kind
    turn.fixed_text = _REFUSALS[kind][language]
    turn.show(
        s.Buttons(options=[s.Option(label=t, action="say", value=t) for t in SUGGESTIONS[language]])
    )
    return "Declined. Reply with one short line only."


async def mark_not_integrated(ctx: RunContext[Turn]) -> str:
    """Call when the feature exists in the software but the assistant cannot do it; then explain the
    manual steps."""
    ctx.deps.scope = "not_integrated"
    return "Noted. Explain the manual steps briefly."


_NUMBER = re.compile(r"\d[\d,]*\d|\d")
_SAVED = re.compile(
    r"(?i)(saved successfully|has been (successfully )?(saved|created|updated|added|deleted)"
    r"|successfully (saved|created|updated|added|deleted)"
    # "you have updated the vendor" claims it; "once you have added it" is an instruction
    r"|(?<!once )(?<!after )(?<!when )(?<!if )\b(you|i|we)( have|'ve) (successfully )?"
    r"(saved|created|updated|added|deleted)\b"
    r"|(save|add|update|delete) (ho gaya|ho gayi|kar diya)|सेव हो गया|सेव कर दिया)"
)
# a weak model sometimes writes a function's name instead of calling it
_TOOL_CALL_AS_TEXT = re.compile(r'\{\s*"name"\s*:\s*"[A-Za-z_]+"\s*,\s*"(parameters|arguments)"')


def writes_a_tool_call(text: str) -> bool:
    """True when the model typed a function call into its answer instead of making the call."""
    return bool(_TOOL_CALL_AS_TEXT.search(text) or _TOOL_NAME.search(text))
_TOOL_NAME = re.compile(
    r"\b(request_save|set_fields|resume_draft|cancel_task|run_report|mark_not_integrated|search_help|open_screen"
    r"|(new|change|search)_(vendor|rack|manufacturer|item)|list_(vendors|racks|manufacturers|items)|draft_[a-z_]+)\b"
)


def numbers(text: str) -> set[str]:
    return {n.replace(",", "") for n in _NUMBER.findall(text)}


def check_reply(text: str, evidence: list[str]) -> str:
    """Returns the problem with a reply, or an empty string when it is safe to show."""
    if _SAVED.search(text):
        return "claims_save"  # the assistant never saves, so it can never report success
    if _TOOL_NAME.search(text) or _TOOL_CALL_AS_TEXT.search(text):
        return "tool_name"
    known = numbers(" ".join(evidence))
    for number in numbers(text):
        if len(number) >= 3 and not any(number in k for k in known):
            return "unknown_number"
    return ""


def leaked_report_dataset(text: str) -> str:
    """The dataset a model named when it wrote a run_report call as text; "" for anything else.

    Only the dataset is taken: the other arguments were made up by the model and are dropped.
    """
    match = re.search(r'"name"\s*:\s*"run_report"\s*,\s*"(?:parameters|arguments)"\s*:\s*\{[^{}]*?"dataset"\s*:\s*"([A-Za-z]+)"', text)
    return match.group(1) if match else ""


# "se neeche" is "below" a level ("reorder level se neeche"), not a card under the reply
_POINTS_BELOW = re.compile(
    r"(?i)(?<!\bse )\bneeche (hai|hain|dekh\w*|di|diya|diye|details)\b|\bhere (are|is) the (details|list|report|table)\b"
    r"|\b(details|list|report|table) (is |are )?(shown )?below\b|(?<!से )नीचे (है|हैं|देख|दी|दिए|दिया)"
)


def points_below(text: str) -> bool:
    """True when the reply sends the user to a card or table under it."""
    return bool(_POINTS_BELOW.search(text))


_FILLED = re.compile(r"(?i)\bbhar (diya|di|gaya|gayi)\b|\bi (have )?filled\b|\bfilled the\b|भर दिया|भर दी|भर गया")


def claims_form_filled(text: str) -> bool:
    """True when a reply says a form was filled. Only a turn that sent a screen command may say so."""
    return bool(_FILLED.search(text))
