"""Stock receiving: the screen is filled with what HIS knows and what the user said; the user saves or posts there.

Batch, expiry, rate, MRP and bill numbers come from the goods and the vendor's bill. The model may only pass on
what the user actually wrote: anything else is dropped here, whatever the model claims.
"""

import json
import re
import uuid
from typing import Any

from pydantic import BaseModel, Field
from pydantic_ai import RunContext

from app.agents.context import Turn
from app.agents.data_agent import NO_PERMISSION, language, not_filled
from app.orchestration.state import Receipt
from app.responses import schemas as s
from app.tools.his_client import HisRejected

SCREEN, FORM_ID = "stock-receiving", "stockReceivingForm"


class ReceivedItem(BaseModel):
    name: str = Field(description="item name as the user said it, with strength")
    quantity: int = Field(default=0, description="packs billed; 0 when not said")
    free: int = Field(default=0, description="free packs; 0 when none")
    batch_no: str = Field(default="", description="only if the user wrote it")
    expiry: str = Field(default="", description="YYYY-MM, only if the user wrote it")
    rate: float = Field(default=0, description="purchase rate per pack, only if the user wrote it")
    mrp: float = Field(default=0, description="MRP per pack, only if the user wrote it")


def _bare(text: str) -> str:
    return re.sub(r"\s+", "", text).lower()


class Said:
    """What the user has written in this conversation, to check values against."""

    def __init__(self, text: str) -> None:
        self.bare = _bare(text)
        self.numbers = {float(n) for n in re.findall(r"\d+(?:\.\d+)?", text)}

    def word(self, value: str) -> str:
        return value.strip() if value.strip() and _bare(value) in self.bare else ""

    def number(self, value: float) -> float:
        return value if value > 0 and float(value) in self.numbers else 0

    def month(self, value: str) -> str:
        found = re.fullmatch(r"(20\d\d)-(0[1-9]|1[0-2])", value.strip())
        if not found:
            return ""
        year = int(found[1])
        return value.strip() if {float(year), float(year % 100)} & self.numbers else ""


def _number(value: float) -> float | int:
    return int(value) if value == int(value) else value


_GENERIC_GOODS = frozenset(
    ["maal", "samaan", "saaman", "saman", "goods", "items", "item", "stock", "dawai", "dawa", "dawaiyan", "medicine", "medicines", "naya", "maal", "new", "goods", "material"]
)
_NAME_THE_ITEM = {
    "en": "tell me the supplier, the item name and the quantity that arrived.",
    "hinglish": "supplier ka naam, item ka naam aur kitni quantity aayi, ye bataiye.",
    "hi": "सप्लायर का नाम, आइटम का नाम और आई हुई मात्रा बताइए।",
}


async def draft_stock_receiving(
    ctx: RunContext[Turn],
    items: list[ReceivedItem],
    vendor: str = "",
    invoice_no: str = "",
    invoice_date: str = "",
    challan_no: str = "",
) -> str:
    """Put goods that have arrived on the Stock Receiving (GRN) screen for the user to check, Save or Post.

    Args:
        items: the FULL list being received, repeating those already on it when changing one.
        vendor: vendor name if the user gave one.
        invoice_no: vendor's invoice/bill number, only if the user wrote it.
        invoice_date: YYYY-MM-DD, only if the user gave a date.
        challan_no: delivery challan number, only if the user wrote it.
    """
    turn = ctx.deps
    if not turn.can("stockReceiving.create"):
        return turn.note(NO_PERMISSION)
    if all(i.name.strip().lower() in _GENERIC_GOODS for i in items):  # "naya maal aaya hai": no item was named
        return not_filled(turn, [_NAME_THE_ITEM[language(turn, turn.message)]])
    said = Said(turn.said)
    try:
        draft = await turn.his.receipt(
            {
                "vendor": turn.masker.unmask(vendor),
                "items": [{"name": turn.masker.unmask(i.name)} for i in items],
            }
        )
    except HisRejected as error:
        return turn.note(str(error))
    if draft["problems"] or not draft["lines"]:
        return not_filled(turn, draft["problems"])

    lines: list[dict[str, Any]] = []
    rows: list[list[str]] = []
    missing: list[str] = []
    for item, found in zip(items, draft["lines"], strict=True):
        line = {
            "itemId": found["itemId"],
            "name": found["itemName"],
            "qty": item.quantity,
            "free": item.free,
            "batch": said.word(turn.masker.unmask(item.batch_no)).upper(),
            "expiry": said.month(item.expiry),
            "rate": _number(said.number(item.rate)),
            "mrp": _number(said.number(item.mrp)),
        }
        lines.append(line)
        rate, mrp = line["rate"] or found["lastRate"] or 0, line["mrp"] or found["lastMrp"] or 0
        need = [
            label
            for label, gap in (
                ("quantity", not line["qty"]),
                ("batch", not line["batch"]),
                ("expiry", found["expirable"] == 1 and not line["expiry"]),
                ("rate", not rate),
                ("MRP", not mrp),
            )
            if gap
        ]
        if need:
            missing.append(f"{line['name']}: {', '.join(need)}")
        rows.append([line["name"], str(line["qty"] or "?"), line["batch"] or "?", line["expiry"] or "?",
                     f"{rate:g}", f"{mrp:g}"])

    invoice = said.word(turn.masker.unmask(invoice_no))
    challan = said.word(turn.masker.unmask(challan_no))
    dated = invoice_date if invoice and re.fullmatch(r"\d{4}-\d{2}-\d{2}", invoice_date) else ""
    previous = turn.state.receipt
    current = Receipt(
        draft_id=previous.draft_id if previous else uuid.uuid4().hex,
        version=previous.version + 1 if previous else 1,
        vendor=draft["vendorName"],
        invoice_no=invoice,
        lines=[f"{x['name']} x {x['qty']} batch {x['batch'] or '?'}" for x in lines],
    )
    turn.state.receipt = current
    turn.command(type="navigate", route=SCREEN)
    turn.command(
        type="patch_fields",
        form_id=FORM_ID,
        draft_id=current.draft_id,
        version=current.version,
        mode="create",
        values={
            "vendorId": str(draft["vendorId"] or ""),
            "receivingAgainstId": "3" if invoice and challan else "2" if challan else "1",
            "invoiceNo": invoice,
            "invoiceDate": dated,
            "challanNo": challan,
            "items": json.dumps(lines, ensure_ascii=False),
        },
    )
    turn.show(s.Table(title="Goods received draft", columns=["Item", "Packs", "Batch", "Expiry", "Rate", "MRP"],
                      rows=rows, total=len(rows)))
    note = "The goods are on the Stock Receiving screen, NOT saved and stock is not added. "
    if missing:
        note += (
            "Still needed (ask, or the user types them on the screen and presses Add Line; never guess): "
            + "; ".join(missing) + ". "
        )
    if not draft["vendorName"]:
        note += "Vendor not chosen. "
    if not invoice and not challan:
        note += "Invoice or challan number not given. "
    return turn.note(
        note + "Rate and MRP not told by the user are from the last receipt: they must check them against the bill. "
        "Tell them to check and press Save Draft or Post there."
    )
