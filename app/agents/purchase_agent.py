"""Purchase orders and requests: HIS matches the names, the screen is filled, the user saves there."""

import json
import re
import uuid
from typing import Literal

from pydantic import BaseModel, Field
from pydantic_ai import RunContext

from app.agents.context import Turn
from app.agents.data_agent import NO_PERMISSION, language, not_filled
from app.agents.draft_items import LIMIT, Asked, merge, starts_new
from app.orchestration.state import Order, Requisition
from app.responses import schemas as s
from app.tools.his_client import HisRejected

SCREEN, FORM_ID = "purchase-order", "purchaseOrderForm"
REQUEST_SCREEN, REQUEST_FORM_ID = "purchase-request", "purchaseRequestForm"


class OrderItem(BaseModel):
    name: str = Field(description="item name as the user said it, with strength")
    quantity: int = Field(default=0, description="number of packs; 0 when the user gave none")


_ONLY_ITEM = {
    "en": "{item} is the only item on this draft. Tell me what to order instead, or clear the screen yourself.",
    "hinglish": "Is draft mein sirf {item} hai. Iski jagah kya chahiye wo batayein, ya screen aap khud clear karein.",
    "hi": "इस ड्राफ़्ट में सिर्फ़ {item} है। इसकी जगह क्या चाहिए वह बताएँ, या स्क्रीन आप खुद ख़ाली करें।",
}
_TOO_MANY = {
    "en": f"I can put at most {LIMIT} items on one draft from chat. Please add the rest on the screen.",
    "hinglish": f"Chat se ek draft mein {LIMIT} item tak hi aate hain. Baaki item screen par add karein.",
    "hi": f"चैट से एक ड्राफ़्ट में {LIMIT} आइटम तक ही आते हैं। बाकी आइटम स्क्रीन पर जोड़ें।",
}


def _full_list(turn: Turn, on_screen: list[str], asked: list[OrderItem]) -> list[Asked] | str:
    """Every item the draft must hold, or the note for the model when the user has to be asked first."""
    said = [Asked(turn.masker.unmask(i.name).strip(), i.quantity) for i in asked if i.name.strip()]
    if on_screen:
        said, problems = merge(turn.masker.unmask(turn.message), on_screen, said)
        if problems:
            return not_filled(turn, problems)
        if not said:
            turn.fixed_text = _ONLY_ITEM[language(turn, turn.message)].format(item=on_screen[0].rpartition(" x ")[0])
            return turn.note("Nothing was changed: that is the only item on the draft.")
    if len(said) > LIMIT:
        turn.fixed_text = _TOO_MANY[language(turn, turn.message)]
        return turn.note(f"Nothing was changed: a draft from chat holds {LIMIT} items.")
    return said


async def draft_purchase_order(
    ctx: RunContext[Turn],
    items: list[OrderItem] | None = None,
    vendor: str = "",
    store_type: Literal["Medical", "General"] = "Medical",
    below_reorder: bool = False,
) -> str:
    """Put a new purchase order on the Purchase Order screen for the user to check and Save.

    Args:
        items: the FULL list wanted on the order, repeating those already on it when changing one.
        vendor: vendor name if the user gave one; empty uses each item's last supplier.
        store_type: Medical unless the user says general store.
        below_reorder: true to order everything below its reorder level instead of naming items.
    """
    turn = ctx.deps
    if not turn.can("purchaseOrder.create"):
        return turn.note(NO_PERMISSION)
    previous = turn.state.order
    # the order on the screen, when this message changes it and does not ask for another one
    same = None if below_reorder or starts_new(turn.message) else previous
    wanted = _full_list(turn, same.lines if same else [], items or [])
    if isinstance(wanted, str):
        return wanted
    try:
        order = await turn.his.order(
            {
                "storeType": same.store_type if same else store_type,
                "vendor": turn.masker.unmask(vendor) or (same.vendor if same else ""),
                "items": [{"name": i.name, "qty": i.quantity} for i in wanted],
                "belowReorder": below_reorder,
            }
        )
    except HisRejected as error:
        return turn.note(str(error))
    if order["problems"] or not order["lines"]:
        turn.state.order = same  # the answer to HIS's question belongs to this order, not to an earlier one
        return not_filled(turn, order["problems"])

    lines = order["lines"]
    current = Order(
        draft_id=previous.draft_id if previous else uuid.uuid4().hex,
        version=previous.version + 1 if previous else 1,
        store_type=order["storeType"],
        vendor=order["vendorName"],
        lines=[f"{line['itemName']} x {line['qty']}" for line in lines],
    )
    turn.state.order = current
    turn.command(type="navigate", route=SCREEN)
    turn.command(
        type="patch_fields",
        form_id=FORM_ID,
        draft_id=current.draft_id,
        version=current.version,
        mode="create",
        values={
            "storeType": current.store_type,
            "vendorId": str(order["vendorId"] or ""),
            "items": json.dumps([{"itemId": line["itemId"], "qty": line["qty"]} for line in lines]),
        },
    )
    rows = [
        [line["itemName"], str(line["qty"]), line["unit"], f"{line['rate']:g}", line["vendorName"]] for line in lines
    ]
    turn.show(s.Table(title="Purchase order draft", columns=["Item", "Packs", "Unit", "Last rate", "Vendor"],
                      rows=rows, total=len(rows)))
    listed = "; ".join(f"{r[0]}: {r[1]} {r[2]} from {r[4] or 'no vendor yet'}" for r in rows)
    return turn.note(
        f"The order is on the Purchase Order screen, NOT saved. {listed}. "
        "Tell the user to check rate, quantity and vendor and press Save there."
    )


async def draft_purchase_request(
    ctx: RunContext[Turn],
    items: list[OrderItem] | None = None,
    to_department: str = "",
    store_type: Literal["Medical", "General"] = "Medical",
    below_reorder: bool = False,
) -> str:
    """Put a new purchase request (department demand to a store, no vendor or price) on the Purchase Request
    screen for the user to check and Save. Use for request, demand, indent or PR; a PO is draft_purchase_order.

    Args:
        items: the FULL list wanted on the request, repeating those already on it when changing one.
        to_department: department or store the request goes to, if the user said one.
        store_type: Medical unless the user says general store.
        below_reorder: true to request everything below its reorder level instead of naming items.
    """
    turn = ctx.deps
    if not turn.can("purchaseRequest.create"):
        return turn.note(NO_PERMISSION)
    previous = turn.state.requisition
    same = None if below_reorder or starts_new(turn.message) else previous
    wanted = _full_list(turn, same.lines if same else [], items or [])
    if isinstance(wanted, str):
        return wanted
    try:
        draft = await turn.his.requisition(
            {
                "storeType": same.store_type if same else store_type,
                "toDepartment": turn.masker.unmask(to_department) or (same.to_department if same else ""),
                "items": [{"name": i.name, "qty": i.quantity} for i in wanted],
                "belowReorder": below_reorder,
            }
        )
    except HisRejected as error:
        return turn.note(str(error))
    if draft["problems"] or not draft["lines"]:
        turn.state.requisition = same
        return not_filled(turn, draft["problems"])

    lines = draft["lines"]
    current = Requisition(
        draft_id=previous.draft_id if previous else uuid.uuid4().hex,
        version=previous.version + 1 if previous else 1,
        store_type=draft["storeType"],
        to_department=draft["toDeptName"],
        lines=[f"{line['itemName']} x {line['qty']}" for line in lines],
    )
    turn.state.requisition = current
    turn.command(type="navigate", route=REQUEST_SCREEN)
    turn.command(
        type="patch_fields",
        form_id=REQUEST_FORM_ID,
        draft_id=current.draft_id,
        version=current.version,
        mode="create",
        values={
            "storeType": current.store_type,
            "toDeptId": str(draft["toDeptId"] or ""),
            "items": json.dumps(
                [{"itemId": x["itemId"], "qty": x["qty"], "name": x["itemName"]} for x in lines], ensure_ascii=False
            ),
        },
    )
    rows = [[x["itemName"], str(x["qty"]), x["unit"], str(x["currentStock"])] for x in lines]
    turn.show(s.Table(title="Purchase request draft", columns=["Item", "Packs", "Unit", "Your stock"],
                      rows=rows, total=len(rows)))
    listed = "; ".join(f"{r[0]}: {r[1]} {r[2]}" for r in rows)
    to = current.to_department or "not chosen yet (ask them to pick To Department on the screen)"
    return turn.note(
        f"The request is on the Purchase Request screen, NOT saved. {listed}. To: {to}. "
        "Tell the user to check it and press Save there."
    )


# "... aur approve bhi kar do": there is no approving tool, and a small model drafts and stays silent about it
_APPROVE = re.compile(r"\bapprove\b|अप्रूव", re.IGNORECASE)
_NOT_BEFORE = re.compile(r"(?:\b(?:don'?t|do not|not|never|mat|nahi|na)\b|मत|नहीं)[^,.;।]{0,20}$", re.IGNORECASE)
_NOT_AFTER = re.compile(r"^\s*(?:(?:mat|nahi|na)\b|मत|नहीं)", re.IGNORECASE)
_NO_APPROVAL = {
    "en": "I can't approve it: after saving, the approving authority approves it in HIS.",
    "hinglish": "Approve main nahi kar sakta: save hone ke baad approval authority HIS mein approve karegi.",
    "hi": "Approve मैं नहीं कर सकता: सेव होने के बाद approval authority HIS में approve करेगी।",
}


def approval_note(turn: Turn, message: str) -> str:
    """Says that approval was not done, when a draft was asked together with it."""
    asked = _APPROVE.search(message)
    drafted = {"draft_purchase_order", "draft_purchase_request"} & set(turn.tools)
    if not (asked and drafted) or "mark_not_integrated" in turn.tools:
        return ""
    if _NOT_BEFORE.search(message[: asked.start()]) or _NOT_AFTER.search(message[asked.end() :]):
        return ""
    turn.tools.append("mark_not_integrated")
    turn.scope = "not_integrated"
    return _NO_APPROVAL[language(turn, message)]
