"""Puts a checked invoice on the Stock Receiving screen. Same HIS call and screen commands as the typed flow:
HIS finds the vendor and each item, the screen is filled, and the user presses Save Draft or Post there.

Unlike the typed flow, the values here come from the bill itself, read and checked in `invoice_reader`. What the
bill does not give is listed in words by this code, never by the model.
"""

import asyncio
import json
import re
import uuid
from typing import Any

from app.agents.context import Turn
from app.agents.invoice_reader import Checked, CheckedLine
from app.forms.matching import normalise
from app.orchestration.state import Receipt, State
from app.responses import schemas as s
from app.tools.his_client import HisRejected

SCREEN, FORM_ID = "stock-receiving", "stockReceivingForm"
MAX_LINES = 30  # HIS takes at most this many items in one draft
# never printed on a supplier's bill: the user chooses them on the screen
NOT_ON_BILL = {
    "en": "Store, Payment mode, GRN date, Freight, GST type",
    "hinglish": "Store, Payment mode, GRN date, Freight, GST type",
    "hi": "स्टोर, पेमेंट मोड, GRN तारीख, फ्रेट, GST टाइप",
}
_TEXT = {
    "en": {
        "done": "{n} item(s) from the invoice are on the Stock Receiving screen. Nothing is saved and no stock is "
                "added: check them and press Save Draft or Post there.",
        "vendor": " Vendor: {name}.",
        "no_vendor": " Vendor not chosen: {why}",
        "bill": " Not on the bill, please fill on the screen: {fields}.",
        "gaps": " Missing from the bill: {rows}.",
        "left": " Not added: {rows}.",
        "check": " Please check: {rows}",
        "total": " The bill's grand total is {total}: compare it with Net Payable on the screen "
                 "(HIS uses the GST rate in Item Master, which can differ from the bill).",
        "blurry": " The photo is blurry: a digit can be misread, so check every number on the screen against the bill, "
                  "or send a clearer photo.",
        "small": " The photo is small: a digit can be misread, so check every number on the screen against the bill, "
                 "or send a bigger photo.",
        "duplicate": "This bill looks already received: GRN {no} dated {date} ({status}) from the same vendor has "
                     "invoice number {invoice}. Nothing was put on the screen, so stock is not added twice. "
                     "If this is a different bill, tell me, or type its items.",
        "none": "I could not find any item on this invoice. Send a clearer photo or the PDF, or type the items.",
        "unmatched": "I read {n} item(s) on the invoice, but HIS has none of them, so no item line was added. {rows}",
        "header": " The vendor, invoice number and date are on the Stock Receiving screen. Nothing is saved.",
        "vendor_missing": " Vendor \"{name}\" is not in Vendor Master. Tap Add vendor below: I fill the Vendor form with "
                          "what this bill printed (name, GSTIN, licence no., phone, address), you add the rest and "
                          "press Save. Then upload the bill again; the GRN on screen is kept under Previous Records.",
        "vendor_missing_no_right": " Vendor \"{name}\" is not in Vendor Master and you are not allowed to add vendors: "
                                   "ask whoever manages Vendor Master to add it, then upload the bill again.",
        "items_missing": " Not in Item Master: {names}. Add them with Add New Item (top right of this screen; it "
                         "brings you back to this GRN) using the details in the table, then upload the bill again.",
        "items_title": "Not in Item Master: add these",
        "add_vendor": "Add vendor {name}",
        "items_missing_add": " Not in Item Master: {names}. Tap Add item below, one item at a time: I fill the Item form "
                             "with what this bill printed (name, HSN, GST, strength, packing when it is plain), you "
                             "choose the rest (groups, salt, manufacturer, dosage form, unit) and press Save. Then upload "
                             "the bill again; the GRN on screen is kept under Previous Records.",
        "add_item": "Add item {name}",
    },
    "hinglish": {
        "done": "Invoice ke {n} item Stock Receiving screen par bhar diye. Kuch save nahi hua aur stock nahi badha: "
                "check karke wahin Save Draft ya Post dabaiye.",
        "vendor": " Vendor: {name}.",
        "no_vendor": " Vendor nahi chuna gaya: {why}",
        "bill": " Bill par nahi hai, screen par bhariye: {fields}.",
        "gaps": " Bill se nahi mila: {rows}.",
        "left": " Add nahi hua: {rows}.",
        "check": " Check kijiye: {rows}",
        "total": " Bill ka grand total {total} hai: screen ke Net Payable se milaiye "
                 "(HIS Item Master ka GST rate leta hai, jo bill se alag ho sakta hai).",
        "blurry": " Photo dhundhli hai: koi digit galat padha ja sakta hai, isliye screen ka har number bill se milaiye, "
                  "ya saaf photo bhejiye.",
        "small": " Photo chhoti hai: koi digit galat padha ja sakta hai, isliye screen ka har number bill se milaiye, "
                 "ya badi photo bhejiye.",
        "duplicate": "Ye bill pehle hi receive ho chuka lagta hai: usi vendor ka GRN {no} ({date}, {status}) is "
                     "invoice number {invoice} ke saath hai. Screen par kuch nahi bhara, taaki stock do baar na badhe. "
                     "Agar ye alag bill hai to bataiye, ya items type kijiye.",
        "none": "Is invoice mein koi item nahi mila. Saaf photo ya PDF bhejiye, ya items type kijiye.",
        "unmatched": "Invoice par {n} item padhe, lekin HIS mein koi match nahi hua, isliye koi item line add nahi hui. "
                     "{rows}",
        "header": " Vendor, invoice number aur date Stock Receiving screen par bhar diye. Kuch save nahi hua.",
        "vendor_missing": " Vendor \"{name}\" Vendor Master mein nahi hai. Neeche Add vendor dabaiye: bill par jo chhapa "
                          "hai (naam, GSTIN, licence no., phone, address) wo main Vendor form mein bhar deta hoon, "
                          "baaki aap bharke Save kijiye. Phir bill dobara upload kijiye; screen ka GRN Previous Records "
                          "mein rakha rahega.",
        "vendor_missing_no_right": " Vendor \"{name}\" Vendor Master mein nahi hai aur aapko vendor add karne ka access "
                                   "nahi hai: Vendor Master sambhalne wale se add karwaiye, phir bill dobara upload "
                                   "kijiye.",
        "items_missing": " Item Master mein nahi hain: {names}. Inhe Add New Item (is screen ke upar daayein; ye wapas "
                         "isi GRN par laata hai) se add kijiye, details table mein hain, phir bill dobara upload kijiye.",
        "items_title": "Item Master mein nahi hain: add kijiye",
        "add_vendor": "Vendor {name} add karo",
        "items_missing_add": " Item Master mein nahi hain: {names}. Neeche Add item dabaiye, ek ek item: bill par jo chhapa "
                             "hai (naam, HSN, GST, strength, aur packing jab saaf ho) wo main Item form mein bhar deta "
                             "hoon, baaki (group, salt, manufacturer, dosage form, unit) aap chuniye aur Save kijiye. Phir "
                             "bill dobara upload kijiye; screen ka GRN Previous Records mein rakha rahega.",
        "add_item": "Item {name} add karo",
    },
}
_TEXT["hi"] = _TEXT["hinglish"]


def _vendor_problem(text: str) -> bool:
    return text.startswith(("No vendor", "Which vendor"))


async def _match(turn: Turn, checked: Checked, lines: list[CheckedLine]) -> tuple[
    dict[str, Any], list[tuple[CheckedLine, dict[str, Any]]], list[str]
]:
    """(vendor draft, [(invoice line, HIS item)], problems). One call when everything matches, else one per item so a
    single unknown item does not hold back the others."""
    asked = {"vendor": checked.vendor_name, "invoiceNo": checked.invoice_no, "items": [{"name": x.name} for x in lines]}
    draft = await turn.his.receipt(asked)
    item_problems = [p for p in draft["problems"] if not _vendor_problem(p)]
    if not item_problems and len(draft["lines"]) == len(lines):
        return draft, list(zip(lines, draft["lines"], strict=True)), []
    answers = await asyncio.gather(
        *(turn.his.receipt({"vendor": asked["vendor"], "items": [{"name": x.name}]}) for x in lines)
    )
    found: list[tuple[CheckedLine, dict[str, Any]]] = []
    problems: list[str] = []
    for line, answer in zip(lines, answers, strict=True):
        if answer["lines"]:
            found.append((line, answer["lines"][0]))
        problems += [p for p in answer["problems"] if not _vendor_problem(p)]
    return draft, found, problems


def _item(line: CheckedLine, found: dict[str, Any]) -> dict[str, Any]:
    item: dict[str, Any] = {
        "itemId": found["itemId"], "name": found["itemName"], "qty": line.qty, "free": line.free,
        "batch": line.batch, "expiry": line.expiry, "rate": _plain(line.rate), "mrp": _plain(line.mrp),
    }
    # only what the bill gave: the screen takes packing and GST from the item master and checks HSN against it
    for key, value in (("discPer", line.disc_pct), ("deal1", line.deal1), ("deal2", line.deal2),
                       ("gst", line.gst_pct)):
        if value:
            item[key] = _plain(value)
    if line.hsn:
        item["hsn"] = line.hsn
    return item


def _gst_note(line: CheckedLine, found: dict[str, Any]) -> str:
    """The screen takes GST from Item Master, so a different rate on the bill moves Net Payable: name the line."""
    master = found.get("gstPer")
    if not line.gst_pct or master is None or abs(float(master) - line.gst_pct) < 0.01:
        return ""
    return f"{found['itemName']}: bill GST {line.gst_pct:g}%, Item Master {float(master):g}%."


def _plain(value: float) -> float | int:
    return int(value) if value == int(value) else value


def vendor_prefill(state: State, name: str) -> dict[str, str]:
    """What the last bill printed about its seller, for the Vendor form, only when that is the vendor being added."""
    saved = state.invoice_vendor
    if not saved or normalise(saved.get("vendorName", "")) != normalise(name):
        return {}
    return {key: value for key, value in saved.items() if key != "vendorName" and value}


MAX_ITEM_BUTTONS = 8  # one button per item the bill has and Item Master lacks
# a pack that is one plain number: 10, 10's, 15'T, 10 TAB, 1x10. "10x10" is two numbers and is never guessed.
_PACK = re.compile(r"^\s*(?:1\s*[x*×]\s*)?(\d{1,5})\s*(?:['’]\s*[sStT]?|s|t|tabs?|caps?|nos?|pcs?)?\.?\s*$", re.IGNORECASE)
_STRENGTH = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s*(mg|mcg|gm|g|ml|iu|%)(?![a-z])", re.IGNORECASE)


def item_prefill(line: CheckedLine) -> dict[str, str]:
    """What the bill printed about an item, for the Item form: only plain facts, never a guess.

    The bill has no group, salt, manufacturer, dosage form or unit: the user chooses those.
    """
    details: dict[str, str] = {}
    if line.hsn:
        details["hsnCode"] = line.hsn
    if line.gst_pct:
        details["gstPer"] = f"{line.gst_pct:g}"
    strengths = {f"{n} {u.lower()}" if u != "%" else f"{n}%" for n, u in _STRENGTH.findall(line.name)}
    if len(strengths) == 1:  # "500MG+125MG" is a combination, written by the user
        details["strength"] = strengths.pop()
    if (pack := _PACK.match(line.pack or "")) and int(pack.group(1)) > 0:
        details["packing"] = str(int(pack.group(1)))
    return details


def prefill(state: State, key: str, name: str) -> dict[str, str]:
    """The details the last bill printed for the vendor or item being added; each is used once, for its own name."""
    if key == "vendor":
        return vendor_prefill(state, name)
    if key == "item":
        return state.invoice_items.pop(name, {}) if name in state.invoice_items else {}
    return {}


def _vendor_absent(checked: Checked, draft: dict[str, Any]) -> bool:
    return bool(checked.vendor_name and not draft["vendorName"]
                and any(p.startswith("No vendor") for p in draft["problems"]))


def _tell_what_to_add(turn: Turn, checked: Checked, draft: dict[str, Any], absent: list[CheckedLine], lang: str) -> str:
    """The vendor or items HIS does not have: what to add, with the bill's own details to add them from."""
    words, text = _TEXT[lang], ""
    # One button group for the vendor and the items: the chat draws only the last group it is sent.
    options: list[s.Option] = []
    if _vendor_absent(checked, draft):
        if turn.can("vendor.create"):
            details = {"vendorName": checked.vendor_name, "gstinNo": checked.vendor_gstin, "dlno": checked.vendor_dl_no,
                       "contactNo": checked.vendor_phone, "address": checked.vendor_address}
            turn.state.invoice_vendor = {key: value for key, value in details.items() if value}
            options.append(s.Option(
                label=words["add_vendor"].format(name=checked.vendor_name), action="new_vendor", value=checked.vendor_name,
            ))
            text += words["vendor_missing"].format(name=checked.vendor_name)
        else:
            text += words["vendor_missing_no_right"].format(name=checked.vendor_name)
    if absent:
        turn.show(s.Table(
            title=words["items_title"], columns=["Item", "HSN", "GST %", "Pack", "MRP", "Rate"],
            rows=[[x.name, x.hsn or "-", f"{x.gst_pct:g}" if x.gst_pct else "-", x.pack or "-",
                   f"{x.mrp:g}" if x.mrp else "-", f"{x.rate:g}" if x.rate else "-"] for x in absent],
            total=len(absent),
        ))
        names = ", ".join(x.name for x in absent)
        if turn.can("item.create"):
            offered = absent[:MAX_ITEM_BUTTONS]
            turn.state.invoice_items = {x.name: item_prefill(x) for x in offered}
            options += [
                s.Option(label=words["add_item"].format(name=x.name), action="new_item", value=x.name) for x in offered
            ]
            text += words["items_missing_add"].format(names=names)
        else:
            text += words["items_missing"].format(names=names)
    if options:
        turn.show(s.Buttons(options=options))
    return text


def _put_on_screen(turn: Turn, draft: dict[str, Any], checked: Checked, items: list[dict[str, Any]]) -> None:
    previous = turn.state.receipt
    current = Receipt(
        draft_id=previous.draft_id if previous else uuid.uuid4().hex,
        version=previous.version + 1 if previous else 1,
        vendor=draft["vendorName"],
        invoice_no=checked.invoice_no,
        lines=[f"{x['name']} x {x['qty']} batch {x['batch'] or '?'}" for x in items],
    )
    turn.state.receipt = current
    turn.command(type="navigate", route=SCREEN)
    turn.command(
        type="patch_fields", form_id=FORM_ID, draft_id=current.draft_id, version=current.version, mode="create",
        values={
            "vendorId": str(draft["vendorId"] or ""),
            "receivingAgainstId": "1",
            "invoiceNo": checked.invoice_no,
            "invoiceDate": checked.invoice_date,
            "challanNo": "",
            "items": json.dumps(items, ensure_ascii=False),
        },
    )


async def fill(turn: Turn, checked: Checked, lang: str, photo: str = "") -> str:
    """Fills the screen and returns the reply. A HIS refusal comes back as the reply text, with nothing on the screen.

    A vendor or item HIS does not have never blocks the rest: everything else is filled, and the reply says what to add.
    """
    words = _TEXT[lang]
    lines = checked.lines[:MAX_LINES]
    if not lines:
        return words["none"]
    try:
        draft, found, problems = await _match(turn, checked, lines)
    except HisRejected as error:
        return str(error)
    if draft.get("duplicates"):
        earlier = draft["duplicates"][0]
        return words["duplicate"].format(
            no=earlier["receivingNo"], date=str(earlier["grnDate"])[:10], status=earlier["status"],
            invoice=earlier["invoiceNo"],
        )
    taken = {id(line) for line, _ in found}
    absent = [line for line in lines if id(line) not in taken]
    to_add = _tell_what_to_add(turn, checked, draft, absent, lang)
    if not found:
        if not problems:
            return words["none"]
        text = words["unmatched"].format(n=len(lines), rows=" | ".join(problems))
        if draft["vendorName"] or checked.invoice_no or checked.invoice_date:  # the header is still worth filling
            _put_on_screen(turn, draft, checked, [])
            text += words["header"]
        text += to_add
        # the amount checks still count: a value read from the wrong row would otherwise sit in the table unchallenged
        if checks := [*checked.warnings, *(n for line in lines for n in line.notes)]:
            text += words["check"].format(rows=" ".join(checks))
        return text

    items = [_item(line, hit) for line, hit in found]
    _put_on_screen(turn, draft, checked, items)
    turn.show(
        s.Table(
            title="Invoice read",
            columns=["Item", "Packs", "Batch", "Expiry", "Rate", "MRP"],
            rows=[[x["name"], str(x["qty"] or "?"), x["batch"] or "?", x["expiry"] or "?",
                   f"{x['rate']:g}" if x["rate"] else "?", f"{x['mrp']:g}" if x["mrp"] else "?"] for x in items],
            total=len(items),
        )
    )

    gaps = []
    for line, hit in found:
        need = [m for m in line.missing if not (m == "expiry" and hit.get("expirable") != 1)]
        if need:
            gaps.append(f"{line.name}: {', '.join(need)}")
    text = words["done"].format(n=len(items))
    why = next((p for p in draft["problems"] if _vendor_problem(p)), checked.vendor_name or "-")
    if draft["vendorName"]:
        text += words["vendor"].format(name=draft["vendorName"])
    elif not _vendor_absent(checked, draft):  # an absent vendor is explained, with its button, further down
        text += words["no_vendor"].format(why=why)
    if not checked.invoice_no:
        gaps.append("invoice number")
    text += words["bill"].format(fields=NOT_ON_BILL[lang])
    if gaps:
        text += words["gaps"].format(rows="; ".join(gaps))
    left = problems + ([f"{len(checked.lines) - MAX_LINES} more item(s) beyond the first {MAX_LINES}"]
                       if len(checked.lines) > MAX_LINES else [])
    if left:
        text += words["left"].format(rows=" | ".join(x.rstrip(".") for x in left))
    text += to_add
    checks = [*checked.warnings, *(n for line, _ in found for n in line.notes), *checked.notes,
              *(note for line, hit in found if (note := _gst_note(line, hit)))]
    if checks:
        text += words["check"].format(rows=" ".join(checks))
    if photo:
        text += words[photo]
    if checked.grand_total:
        text += words["total"].format(total=f"{checked.grand_total:.2f}")
    return text
