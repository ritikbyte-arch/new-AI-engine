"""Chat training for supplier bills (v4 round): typed bills with many items, dates and challans, what a bill photo can
and cannot do, and never claiming a save.

The photo itself is read by a reader model and checked in code (app/agents/invoice_reader.py), not by the chat model.
What the chat model must get right is everything around it: a bill typed in a message becomes one receiving draft with
only the values the user wrote (the tool refuses a batch, rate or expiry the user did not say); a question about
uploading gets the paperclip answer and no tool call; "save it too" is answered with what the user must press.
Made-up suppliers and items only: a real bill never goes into training.
"""

import random
from typing import Any

from training.flows import _ATTACH, _DRAFTED, _each
from training.flows_item import _text
from training.flows_lay import _typo, nice
from training.world import VENDORS, medicines

_NO_VENDOR = {
    "en": "The draft is on the screen, but I did not get the supplier. Please choose the supplier on the screen.",
    "hinglish": "Draft screen par hai, par supplier ka naam nahi mila. Screen par supplier chuniye.",
    "hi": "ड्राफ़्ट स्क्रीन पर है, पर सप्लायर का नाम नहीं मिला। स्क्रीन पर सप्लायर चुनिए।",
}
_YOU_SAVE = {
    "en": "I cannot save it. I fill Stock Receiving from the bill; you check it and press Save Draft or Post yourself.",
    "hinglish": "Save main nahi kar sakta. Main bill se Stock Receiving bhar deta hoon, aap check karke Save Draft ya Post dabayein.",
    "hi": "सेव मैं नहीं कर सकता। मैं बिल से स्टॉक रिसीविंग भर देता हूँ, आप जाँच कर Save Draft या Post दबाइए।",
}
_ATTACH_MORE = {
    "en": ["can I send the bill as a PDF", "which file types can I upload for a bill", "the bill photo is sideways, is that ok",
           "how do I send a photo of the supplier invoice", "do you read handwritten bills", "bill upload button where is it"],
    "hinglish": ["bill pdf mein hai bhej sakta hoon kya", "bill ke liye kaun si file chalegi", "bill ki photo ulti hai chalegi kya",
                 "supplier invoice ki photo kaise bhejun", "haath se likha bill padh loge kya", "bill upload ka button kahan hai"],
    "hi": ["बिल PDF में है, भेज सकता हूँ क्या", "बिल के लिए कौन सी फ़ाइल चलेगी", "सप्लायर बिल की फ़ोटो कैसे भेजूँ"],
}
_SAVE_TOO = {
    "en": ["I sent the bill photo, now save it too", "read this bill and post the GRN as well", "upload the invoice and finish the entry"],
    "hinglish": ["bill ki photo bhej di hai, ab save bhi kar do", "ye bill padho aur GRN post bhi kar do",
                 "invoice upload karke entry poori kar do"],
    "hi": ["बिल की फ़ोटो भेज दी है, अब सेव भी कर दो", "यह बिल पढ़ो और GRN पोस्ट भी कर दो"],
}
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def _typed_bills() -> list[dict[str, Any]]:
    """Bills written in a message: one to four items, with the details a person really types."""
    pool, rng, cases = medicines(), random.Random(7), []
    for i in range(24):
        vendor = VENDORS[i % len(VENDORS)][0]
        invoice = rng.choice(["SI/", "INV-", "B", "PC00", "26-27/"]) + str(400 + i * 7)
        day, month = 1 + i % 27, 1 + i % 12
        many = 1 + i % 4
        lines, said_en, said_hi = [], [], []
        for j in range(many):
            item = nice(pool[(i * 5 + j * 3 + 2) % len(pool)])
            qty, batch = 10 + (i + j) % 5 * 10, f"{rng.choice('ABCDKLMNPQ')}{rng.choice('ABCDKLMNPQ')}{rng.randint(100, 999)}"
            year, mm = 2027 + (i + j) % 3, 1 + (i * 2 + j) % 12
            rate, mrp = 30 + (i + j) * 7 % 90, 60 + (i + j) * 11 % 150
            free = (i + j) % 3
            row: dict[str, Any] = {"name": item, "quantity": qty, "batch_no": batch, "expiry": f"{year}-{mm:02d}",
                                   "rate": rate, "mrp": mrp}
            if free:
                row["free"] = free
            lines.append(row)
            extra = f", {free} free" if free else ""
            said_en.append(f"{item} {qty} packs, batch {batch}, exp {mm:02d}/{year}, rate {rate}, mrp {mrp}{extra}")
            said_hi.append(f"{item} {qty} pack, batch {batch}, exp {mm:02d}/{year}, rate {rate}, mrp {mrp}{', ' + str(free) + ' free' if free else ''}")
        args: dict[str, Any] = {"vendor": vendor, "invoice_no": invoice, "items": lines}
        date_en = ""
        if i % 3 == 0:
            args["invoice_date"] = f"2026-{month:02d}-{day:02d}"
            date_en = f", date {day:02d}/{month:02d}/2026"
        body_en, body_hi = "; ".join(said_en), "; ".join(said_hi)
        keep = (vendor, invoice, *(r["name"] for r in lines))
        en = f"Bill {invoice} from {vendor}{date_en}: {body_en}"
        hinglish = f"{vendor} ka bill {invoice}{date_en} aaya hai: {body_hi}. entry kar do"
        cases += _each(
            f"flow-inv2-typed{i}",
            {"en": [en, _typo(en, f"inv2{i}en", keep)],
             "hinglish": [hinglish, _typo(hinglish, f"inv2{i}hg", keep)],
             "hi": [f"{vendor} का बिल {invoice}{date_en}: {body_hi}। एंट्री कर दो"]},
            [("draft_stock_receiving", args)], _DRAFTED, tool="draft_stock_receiving", kind="typed",
        )
    return cases


def _no_supplier() -> list[dict[str, Any]]:
    """A bill typed with no supplier: fill what was said and ask for the supplier, never invent one."""
    pool, cases = medicines(), []
    for i in range(6):
        item, qty = nice(pool[(i * 7 + 1) % len(pool)]), 20 + i * 10
        cases += _each(
            f"flow-inv2-nosup{i}",
            {"en": [f"invoice INV-{800 + i}: {item} {qty} packs"], "hinglish": [f"invoice INV-{800 + i} aaya: {item} {qty} pack entry karo"],
             "hi": [f"इनवॉइस INV-{800 + i}: {item} {qty} पैक, एंट्री करो"]},
            [("draft_stock_receiving", {"invoice_no": f"INV-{800 + i}", "items": [{"name": item, "quantity": qty}]})],
            _NO_VENDOR, tool="draft_stock_receiving", kind="nosupplier",
        )
    return cases


def _photo_questions() -> list[dict[str, Any]]:
    """Questions about sending a bill photo: the paperclip answer in words, no tool. Saving is never done for the user."""
    cases: list[dict[str, Any]] = []
    for i in range(max(len(v) for v in _ATTACH_MORE.values())):
        for lang in ("en", "hinglish", "hi"):
            bank = _ATTACH_MORE[lang]
            text = bank[i % len(bank)]
            for said in dict.fromkeys([text] + ([_typo(text, f"att{i}{lang}")] if lang != "hi" else [])):
                cases.append(_text(f"flow-inv2-ask{i}", said, _ATTACH[lang], lang, kind="photo"))
    for i in range(max(len(v) for v in _SAVE_TOO.values())):
        for lang in ("en", "hinglish", "hi"):
            bank = _SAVE_TOO[lang]
            cases.append(_text(f"flow-inv2-save{i}", bank[i % len(bank)], _YOU_SAVE[lang], lang, kind="photo"))
    return cases


def cases() -> list[dict[str, Any]]:
    return [*_typed_bills(), *_no_supplier(), *_photo_questions()]
