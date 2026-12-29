"""An order or request already on the screen: a small model sends only what the user just said, so code keeps the rest."""

import json
from typing import Any

import pytest

from app.agents.draft_items import Asked, merge, starts_new
from app.orchestration.orchestrator import Orchestrator, Request
from app.responses.schemas import AssistantReply as Reply
from tests.conftest import Script, identity
from tests.fake_his import FakeHis

BUYER = frozenset({"purchaseOrder.create", "purchaseOrder.read"})
REQUESTER = frozenset({"purchaseRequest.create"})
ON_ORDER = ["DOLO 650MG TAB x 20", "CETIRIZINE 10MG TAB x 5"]


def order(vendor: str = "", **items: int) -> tuple[str, dict[str, Any]]:
    return "draft_purchase_order", {"vendor": vendor, "items": _items(items)}


def request(department: str = "", **items: int) -> tuple[str, dict[str, Any]]:
    return "draft_purchase_request", {"to_department": department, "items": _items(items)}


def _items(items: dict[str, int]) -> list[dict[str, Any]]:
    return [{"name": name.replace("_", " "), "quantity": qty} for name, qty in items.items()]


async def chat(engine: Orchestrator, script: Script, caps: frozenset[str], *turns: tuple[str, Any]) -> list[Reply]:
    replies = []
    for said, call in turns:
        script.steps = [[call], "Draft screen par hai."]
        replies.append(await engine.handle(identity(caps), Request(said)))
    return replies


def on_screen(reply: Reply) -> dict[str, int]:
    return {row[0]: int(row[1]) for row in next(c for c in reply.components if c.type == "table").rows}


def sent(reply: Reply) -> dict[str, str]:
    return next(c for c in reply.commands if c.type == "patch_fields").values


@pytest.mark.parametrize("said", [
    "isme Cetirizine 10 ke 5 pack bhi add karo", "add Cetirizine 10 5 packs to the order too",
    "order mein Cetirizine 10 5 pack bhi jod do", "aur Cetirizine 10 bhi, 5 pack",
])
async def test_an_added_item_keeps_the_items_and_the_vendor(
    engine: Orchestrator, script: Script, his: FakeHis, said: str
) -> None:
    _, second = await chat(engine, script, BUYER,
                           ("Dolo 650 ke 20 pack ka PO Sharma Medicals se", order("Sharma Medicals", Dolo_650=20)),
                           (said, order(Cetirizine_10=5)))

    assert on_screen(second) == {"DOLO 650MG TAB": 20, "CETIRIZINE 10": 5}
    assert sent(second)["vendorId"] == "102" and len(json.loads(sent(second)["items"])) == 2


async def test_a_changed_quantity_keeps_the_other_items(engine: Orchestrator, script: Script, his: FakeHis) -> None:
    _, second = await chat(engine, script, BUYER,
                           ("Dolo 650 20 aur Cetirizine 10 5 ka PO Sharma se", order("Sharma", Dolo_650=20, Cetirizine_10=5)),
                           ("Dolo 20 ki jagah 30 pack kar do", order(Dolo=30)))

    assert on_screen(second) == {"DOLO 650MG TAB": 30, "CETIRIZINE 10": 5} and sent(second)["vendorId"] == "102"


async def test_only_the_vendor_is_changed(engine: Orchestrator, script: Script, his: FakeHis) -> None:
    _, second = await chat(engine, script, BUYER, ("Dolo 650 ka PO, 20 pack", order(Dolo_650=20)),
                           ("vendor Sharma Medicals kar do", order("Sharma Medicals")))

    assert on_screen(second) == {"DOLO 650MG TAB": 20} and sent(second)["vendorId"] == "102"


@pytest.mark.parametrize("call", [order(Dolo_650=20), order(Cetirizine_10=5), order(Cetirizine_10=0)])
async def test_a_removed_item_leaves_the_rest_whichever_list_the_model_sends(
    engine: Orchestrator, script: Script, his: FakeHis, call: Any
) -> None:
    _, second = await chat(engine, script, BUYER,
                           ("Dolo 650 20 aur Cetirizine 10 5 ka PO Sharma se", order("Sharma", Dolo_650=20, Cetirizine_10=5)),
                           ("Cetirizine hata do", call))

    assert on_screen(second) == {"DOLO 650MG TAB": 20} and sent(second)["vendorId"] == "102"


async def test_removing_the_only_item_says_so_and_changes_nothing(
    engine: Orchestrator, script: Script, his: FakeHis
) -> None:
    _, second = await chat(engine, script, BUYER, ("Dolo 650 ka PO, 20 pack", order(Dolo_650=20)),
                           ("Dolo hata do", order(Dolo_650=20)))

    assert second.commands == [] and "DOLO 650MG TAB" in second.text
    assert his.calls.count("purchase/draft") == 1


async def test_a_new_order_starts_empty(engine: Orchestrator, script: Script, his: FakeHis) -> None:
    _, second = await chat(engine, script, BUYER,
                           ("Dolo 650 ke 20 pack ka PO Sharma se", order("Sharma", Dolo_650=20)),
                           ("ab Cetirizine 10 ke 5 pack ka PO bana do", order(Cetirizine_10=5)))

    assert on_screen(second) == {"CETIRIZINE 10": 5} and sent(second)["vendorId"] == ""


async def test_the_answer_to_how_many_joins_the_order_it_was_asked_for(
    engine: Orchestrator, script: Script, his: FakeHis
) -> None:
    """HIS asked "how many?" about a NEW order: the answer must not pull in the items of the earlier one."""
    await chat(engine, script, BUYER, ("Dolo 650 ke 20 pack ka PO", order(Dolo_650=20)))
    his.order_problems = ["How many packs of CETIRIZINE 10?"]
    await chat(engine, script, BUYER, ("Cetirizine 10 ka PO bana do", order(Cetirizine_10=0)))
    his.order_problems = []
    (third,) = await chat(engine, script, BUYER, ("5 pack", order(Cetirizine_10=5)))
    assert on_screen(third) == {"CETIRIZINE 10": 5}

    his.order_problems = ["How many packs of AMLODIPINE 5?"]
    await chat(engine, script, BUYER, ("isme Amlodipine 5 bhi add karo", order(Amlodipine_5=0)))
    his.order_problems = []
    (last,) = await chat(engine, script, BUYER, ("8 pack", order(Amlodipine_5=8)))
    assert on_screen(last) == {"CETIRIZINE 10": 5, "AMLODIPINE 5": 8}


async def test_a_purchase_request_keeps_its_items_and_department(
    engine: Orchestrator, script: Script, his: FakeHis
) -> None:
    _, second, third = await chat(
        engine, script, REQUESTER,
        ("Dolo 650 ke 4 pack ki request Main Store ko", request("Main Store", Dolo_650=4)),
        ("isme Cetirizine 10 ke 5 pack bhi add karo", request(Cetirizine_10=5)),
        ("Dolo hata do", request(Dolo_650=4)))

    assert on_screen(second) == {"DOLO 650MG TAB": 4, "CETIRIZINE 10": 5} and sent(second)["toDeptId"] == "7"
    assert on_screen(third) == {"CETIRIZINE 10": 5} and sent(third)["toDeptId"] == "7"


@pytest.mark.parametrize(("said", "new"), [
    ("Dolo 650 ke 10 ka PO Sharma Medicals se", True), ("Cetirizine 10 ke 20 patte mangwa do", True),
    ("order 10 strips of Dolo", True), ("ward ke liye Dolo 10 chahiye, purchase request bana do", True),
    ("ek naya PO bana do, usme Dolo 10", True), ("make another order with Dolo 10", True),
    ("isme Dolo 10 bhi add karo", False), ("is order mein Dolo 10 pack bana do", False), ("add Dolo to the PO", False),
    ("Dolo 10 bhi chahiye", False), ("not 20, make it 35 packs", False), ("30 pack karo", False), ("DOLO 650MG TAB", False),
    ("Dolo hata do order se", False), ("PO ka vendor Sharma kar do", False),
    ("Cetirizine nahi chahiye", False),
])
def test_when_a_sentence_starts_another_order(said: str, new: bool) -> None:
    assert starts_new(said) is new


@pytest.mark.parametrize(("said", "asked", "left"), [
    # the model may send the whole list, as it is asked to: the result is the same
    ("Cetirizine 8 kar do", [("DOLO 650MG TAB", 20), ("Cetirizine 10", 8)], {"DOLO 650MG TAB": 20, "CETIRIZINE 10MG TAB": 8}),
    ("Dolo ki jagah Amlodipine 5 ke 10 pack", [("Amlodipine 5", 10)], {"CETIRIZINE 10MG TAB": 5, "Amlodipine 5": 10}),
    ("replace Dolo with Amlodipine 5, 10 packs", [("Amlodipine 5", 10)], {"CETIRIZINE 10MG TAB": 5, "Amlodipine 5": 10}),
    ("Amlodipine 5 ke 10 add karo aur Dolo hata do", [("Amlodipine 5", 10)], {"CETIRIZINE 10MG TAB": 5, "Amlodipine 5": 10}),
    ("remove Dolo and add Amlodipine 5, 10 packs", [("Amlodipine 5", 10)], {"CETIRIZINE 10MG TAB": 5, "Amlodipine 5": 10}),
    # a number the model made up for the item to remove does not keep it; the user's own new number does
    ("Cetirizine hata do", [("Cetirizine", 9)], {"DOLO 650MG TAB": 20}),
    ("Dolo 20 hata kar 30 karo", [("Dolo", 30)], {"DOLO 650MG TAB": 30, "CETIRIZINE 10MG TAB": 5}),
    ("Dolo mat hatao, Cetirizine 8 karo", [("Cetirizine", 8)], {"DOLO 650MG TAB": 20, "CETIRIZINE 10MG TAB": 8}),
    ("Dolo aur Cetirizine hata do, Amlodipine 5 ke 10 daalo", [("Amlodipine 5", 10)], {"Amlodipine 5": 10}),
    ("Cetirizine nahi chahiye", [("Cetirizine 10", 5)], {"DOLO 650MG TAB": 20}),
    ("I don't need Cetirizine", [("DOLO 650MG TAB", 20)], {"DOLO 650MG TAB": 20}),
    # a typo the code cannot match: the model's own list decides
    ("setrizin hata do", [("DOLO 650MG TAB", 20)], {"DOLO 650MG TAB": 20}),
    ("setrizin hata do", [("CETIRIZINE 10MG TAB", 0)], {"DOLO 650MG TAB": 20}),
    # named again without a number: its quantity stays
    ("isme Amlodipine 5 ke 10 bhi add karo", [("DOLO 650MG TAB", 0), ("Amlodipine 5", 10)],
     {"DOLO 650MG TAB": 20, "CETIRIZINE 10MG TAB": 5, "Amlodipine 5": 10}),
    # another strength is another item
    ("isme Dolo 1000 ke 10 bhi add karo", [("Dolo 1000", 10)], {"DOLO 650MG TAB": 20, "CETIRIZINE 10MG TAB": 5, "Dolo 1000": 10}),
])
def test_what_is_left_on_the_order(said: str, asked: list[tuple[str, int]], left: dict[str, int]) -> None:
    merged = merge(said, ON_ORDER, [Asked(name, qty) for name, qty in asked])
    assert ({i.name: i.quantity for i in merged.items}, merged.problems) == (left, [])


def test_two_strengths_of_one_name_are_asked_not_guessed() -> None:
    both = ["DOLO 650MG TAB x 20", "DOLO 1000MG TAB x 5"]
    asked = merge("Dolo hata do", both, [Asked("Dolo", 0)])
    assert asked.problems == ['Which item is "Dolo"? DOLO 650MG TAB, DOLO 1000MG TAB']
    clear = merge("Dolo 1000 hata do", both, [Asked("Dolo 1000", 0)])
    assert [(i.name, i.quantity) for i in clear.items] == [("DOLO 650MG TAB", 20)] and not clear.problems


async def test_more_items_than_his_takes_at_once_are_left_to_the_screen(
    engine: Orchestrator, script: Script, his: FakeHis
) -> None:
    many = {f"Item_{i}": 5 for i in range(30)}
    _, second = await chat(engine, script, BUYER, ("ye sab ka PO bana do", order(**many)),
                           ("isme Dolo 650 ke 5 bhi add karo", order(Dolo_650=5)))
    assert second.commands == [] and "30" in second.text
