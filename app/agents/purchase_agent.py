"""Purchase orders and requests: HIS matches the names, the screen is filled, the user saves there."""

import json
import uuid
from typing import Literal

from pydantic import BaseModel, Field
from pydantic_ai import RunContext

from app.agents.context import Turn
from app.agents.data_agent import NO_PERMISSION
from app.orchestration.state import Order, Requisition
from app.responses import schemas as s
from app.tools.his_client import HisRejected

SCREEN, FORM_ID = "purchase-order", "purchaseOrderForm"
REQUEST_SCREEN, REQUEST_FORM_ID = "purchase-request", "purchaseRequestForm"


class OrderItem(BaseModel):
    name: str = Field(description="item name as the user said it, with strength")
    quantity: int = Field(default=0, description="number of packs; 0 when the user gave none")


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
    try:
        order = await turn.his.order(
            {
                "storeType": store_type,
                "vendor": turn.masker.unmask(vendor),
                "items": [{"name": turn.masker.unmask(i.name), "qty": i.quantity} for i in items or []],
                "belowReorder": below_reorder,
            }
        )
    except HisRejected as error:
        return turn.note(str(error))
    if order["problems"] or not order["lines"]:
        return turn.note("Nothing was put on the screen. Ask the user: " + " | ".join(order["problems"]))

    lines = order["lines"]
    previous = turn.state.order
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
    try:
        draft = await turn.his.requisition(
            {
                "storeType": store_type,
                "toDepartment": turn.masker.unmask(to_department),
                "items": [{"name": turn.masker.unmask(i.name), "qty": i.quantity} for i in items or []],
                "belowReorder": below_reorder,
            }
        )
    except HisRejected as error:
        return turn.note(str(error))
    if draft["problems"] or not draft["lines"]:
        return turn.note("Nothing was put on the screen. Ask the user: " + " | ".join(draft["problems"]))

    lines = draft["lines"]
    previous = turn.state.requisition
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
