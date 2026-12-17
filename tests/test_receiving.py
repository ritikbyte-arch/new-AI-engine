"""Stock receiving: the screen is filled with what HIS knows and what the user said, never a guessed batch or price."""

import json
from typing import Any

from app.orchestration.orchestrator import Orchestrator, Request
from tests.conftest import Script, identity
from tests.fake_his import FakeHis

RECEIVER = frozenset({"stockReceiving.create", "purchaseOrder.read"})
SAID = "Sharma Medicals ka bill INV-42 aaya: Dolo 650 10 pack batch AB12 expiry 05/2028 rate 90 mrp 120"


def receipt(**item: Any) -> tuple[str, dict[str, Any]]:
    line = {"name": "Dolo 650", "quantity": 10, "batch_no": "AB12", "expiry": "2028-05", "rate": 90, "mrp": 120}
    return ("draft_stock_receiving", {"vendor": "Sharma Medicals", "invoice_no": "INV-42", "items": [line | item]})


def patched(reply: Any) -> dict[str, Any]:
    patch = next(c for c in reply.commands if c.type == "patch_fields")
    assert patch.form_id == "stockReceivingForm"
    return {**patch.values, "items": json.loads(patch.values["items"])}


async def test_what_was_said_is_put_on_the_screen_and_not_saved(
    engine: Orchestrator, script: Script, his: FakeHis
) -> None:
    script.steps = [[receipt()], "Stock Receiving screen par bhar diya. Check karke Save Draft dabaiye."]

    reply = await engine.handle(identity(RECEIVER), Request(SAID))

    assert next(c for c in reply.commands if c.type == "navigate").route == "stock-receiving"
    values = patched(reply)
    assert (values["vendorId"], values["invoiceNo"], values["receivingAgainstId"]) == ("102", "INV-42", "1")
    assert values["items"] == [
        {"itemId": 501, "name": "DOLO 650MG TAB", "qty": 10, "free": 0, "batch": "AB12", "expiry": "2028-05",
         "rate": 90, "mrp": 120}
    ]
    assert not any(c.type == "confirm_card" for c in reply.components) and his.prepared == []


async def test_a_batch_price_or_bill_number_the_user_never_said_is_dropped(
    engine: Orchestrator, script: Script, his: FakeHis
) -> None:
    script.steps = [[receipt(batch_no="ZZ99", expiry="2031-01", rate=55, mrp=77)], "Batch aur expiry screen par bhariye."]

    reply = await engine.handle(identity(RECEIVER), Request("Dolo 650 ke 10 pack receive karo"))

    values = patched(reply)
    line = values["items"][0]
    assert (line["batch"], line["expiry"], line["rate"], line["mrp"], values["invoiceNo"]) == ("", "", 0, 0, "")
    assert "batch" in " ".join(script.seen).lower()


async def test_a_batch_said_in_an_earlier_message_is_kept(
    engine: Orchestrator, script: Script, his: FakeHis
) -> None:
    script.steps = ["Kitne pack?"]
    await engine.handle(identity(RECEIVER), Request("Dolo 650 batch AB12 expiry 05/28 aaya hai"))
    script.steps = [[receipt()], "Bhar diya."]

    reply = await engine.handle(identity(RECEIVER), Request("10 pack"))

    assert patched(reply)["items"][0]["batch"] == "AB12"
    assert patched(reply)["items"][0]["expiry"] == "2028-05"


async def test_receiving_needs_the_stock_receiving_screen(
    engine: Orchestrator, script: Script, his: FakeHis
) -> None:
    script.steps = [[receipt()], "Permission nahi hai."]

    reply = await engine.handle(identity(), Request(SAID))

    assert "purchase/receivingDraft" not in his.calls and reply.commands == []
