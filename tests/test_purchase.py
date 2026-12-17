import json

from app.orchestration.orchestrator import Orchestrator, Request
from tests.conftest import Script, identity
from tests.fake_his import FakeHis

BUYER = frozenset({"purchaseOrder.create", "purchaseOrder.read"})
ORDER = ("draft_purchase_order", {"vendor": "Sharma Medicals", "items": [{"name": "Dolo 650", "quantity": 10}]})


async def test_the_order_is_put_on_the_screen_and_not_saved(
    engine: Orchestrator, script: Script, his: FakeHis
) -> None:
    script.steps = [[ORDER], "Purchase Order screen par bhar diya hai. Check karke Save dabaiye."]

    reply = await engine.handle(identity(BUYER), Request("Dolo 650 ke 10 ka PO Sharma Medicals se"))

    assert next(c for c in reply.commands if c.type == "navigate").route == "purchase-order"
    patch = next(c for c in reply.commands if c.type == "patch_fields")
    assert (patch.form_id, patch.values["vendorId"], patch.values["storeType"]) == ("purchaseOrderForm", "102", "Medical")
    assert json.loads(patch.values["items"]) == [{"itemId": 501, "qty": 10}]
    assert next(c for c in reply.components if c.type == "table").rows[0][:2] == ["DOLO 650MG TAB", "10"]
    assert not any(c.type == "confirm_card" for c in reply.components) and his.prepared == []


async def test_a_correction_updates_the_same_draft(engine: Orchestrator, script: Script, his: FakeHis) -> None:
    script.steps = [[ORDER], "Bhar diya."]
    first = await engine.handle(identity(BUYER), Request("Dolo ka PO"))
    script.steps = [[ORDER], "Quantity badal di."]
    second = await engine.handle(identity(BUYER), Request("quantity 10 hi rakho"))

    a = next(c for c in first.commands if c.type == "patch_fields")
    b = next(c for c in second.commands if c.type == "patch_fields")
    assert (a.draft_id, b.version) == (b.draft_id, a.version + 1)
    assert "Purchase order on screen" in script.seen[-2] and "DOLO 650MG TAB x 10" in script.seen[-2]


async def test_an_unclear_name_is_asked_not_guessed(engine: Orchestrator, script: Script, his: FakeHis) -> None:
    his.order_problems = ['Which item is "dolo"? DOLO 650MG TAB, DOLO 1000MG TAB']
    script.steps = [[ORDER], "Kaun sa Dolo chahiye?"]

    reply = await engine.handle(identity(BUYER), Request("dolo ka PO"))

    assert reply.commands == [] and "DOLO 1000MG TAB" in " ".join(script.seen)


async def test_ordering_needs_the_purchase_order_screen(engine: Orchestrator, script: Script, his: FakeHis) -> None:
    script.steps = [[ORDER], "Permission nahi hai."]

    reply = await engine.handle(identity(), Request("PO bana do"))

    assert "purchase/draft" not in his.calls and reply.commands == []


REQUESTER = frozenset({"purchaseRequest.create", "purchaseOrder.read"})
REQUEST = ("draft_purchase_request", {"to_department": "Main Store", "items": [{"name": "Dolo 650", "quantity": 4}]})


async def test_a_purchase_request_is_put_on_its_screen_and_not_saved(
    engine: Orchestrator, script: Script, his: FakeHis
) -> None:
    script.steps = [[REQUEST], "Purchase Request screen par bhar diya hai. Check karke Save dabaiye."]

    reply = await engine.handle(identity(REQUESTER), Request("Dolo 650 ke 4 pack Main Store se mangwao"))

    assert next(c for c in reply.commands if c.type == "navigate").route == "purchase-request"
    patch = next(c for c in reply.commands if c.type == "patch_fields")
    assert (patch.form_id, patch.values["toDeptId"], patch.values["storeType"]) == ("purchaseRequestForm", "7", "Medical")
    assert json.loads(patch.values["items"]) == [{"itemId": 501, "qty": 4, "name": "DOLO 650MG TAB"}]
    assert next(c for c in reply.components if c.type == "table").rows[0][:2] == ["DOLO 650MG TAB", "4"]
    assert not any(c.type == "confirm_card" for c in reply.components) and his.prepared == []


async def test_a_request_correction_updates_the_same_draft(
    engine: Orchestrator, script: Script, his: FakeHis
) -> None:
    script.steps = [[REQUEST], "Bhar diya."]
    first = await engine.handle(identity(REQUESTER), Request("Dolo ki request"))
    script.steps = [[REQUEST], "Badal diya."]
    second = await engine.handle(identity(REQUESTER), Request("4 hi rakho"))

    a = next(c for c in first.commands if c.type == "patch_fields")
    b = next(c for c in second.commands if c.type == "patch_fields")
    assert (a.draft_id, b.version) == (b.draft_id, a.version + 1)
    assert "Purchase request on screen" in script.seen[-2] and "DOLO 650MG TAB x 4" in script.seen[-2]


async def test_requesting_needs_the_purchase_request_screen(
    engine: Orchestrator, script: Script, his: FakeHis
) -> None:
    script.steps = [[REQUEST], "Permission nahi hai."]

    reply = await engine.handle(identity(BUYER), Request("request bana do"))

    assert "purchase/requestDraft" not in his.calls and reply.commands == []
