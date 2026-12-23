"""Item Master (Medical Store Item Master) runs on the form engine from its config file: names to ids over HIS lists."""

from typing import Any

import pytest

from app.agents import action_agent, data_agent
from app.forms.module import modules
from app.orchestration import tool_scope
from app.orchestration.orchestrator import Orchestrator, Request
from app.orchestration.state import State
from app.responses import schemas as s
from tests import test_invoice as inv
from tests.conftest import Script, identity
from tests.fake_his import ITEM_LOOKUPS, FakeHis
from tests.test_flow import of

ITEM = frozenset({"item.read", "item.create", "item.update"})
FULL = {
    "name": "Test Tab 650", "subGroup": "tablets", "subSubGroup": "analgesic", "salt": "paracetamol",
    "manufacturer": "cipla", "dosageForm": "tablet", "purchaseUnit": "strip", "packing": "10",
    "hsnCode": "30049099", "gstPer": "12", "strength": "650 mg",
}


def patch_of(reply: Any) -> Any:
    return next(c for c in reply.commands if c.type == "patch_fields")


async def fill(engine: Orchestrator, script: Script, fields: dict[str, str], message: str = "naya item add karo") -> Any:
    script.steps = [[("new_item", {"fields": fields})], "Baaki bataiye."]
    return await engine.handle(identity(ITEM), Request(message=message))


# ---- the module file ----

def test_item_is_a_registered_add_only_module() -> None:
    item = modules()["item"]
    assert item.create_only and item.screen == "store-item-master" and item.form_id == "storeItemMasterForm"
    assert {"subGroup", "subSubGroup", "salt", "manufacturer", "dosageForm", "purchaseUnit", "gstPer"} <= set(item.args())
    names = {t.__name__ for t in [*action_agent.tools(), *data_agent.tools()]}
    assert {"new_item", "open_item_screen"} <= names
    # HIS lists at most 500 items, so a search or a change from chat would answer wrongly
    assert not {"change_item", "search_item", "list_items"} & names


def test_a_sub_sub_group_follows_its_sub_group_and_the_model_gets_names_not_ids() -> None:
    item = modules()["item"]
    sub_sub = next(f for f in item.fields if f.key == "subSubCategoryId")
    assert (sub_sub.lookup, sub_sub.parent, sub_sub.arg) == ("subSubGroup", "subCategoryId", "subSubGroup")
    assert "subCategoryId" not in item.args() and "manufacturerId" not in item.args()


# ---- filling the form ----

async def test_a_new_item_is_filled_by_name_over_the_lists_of_the_screen(
    engine: Orchestrator, script: Script, his: FakeHis
) -> None:
    reply = await fill(engine, script, FULL)
    patch = patch_of(reply)
    assert patch.form_id == "storeItemMasterForm"
    assert next(c for c in reply.commands if c.type == "navigate").route == "store-item-master"
    assert (patch.values["subCategoryId"], patch.values["subSubCategoryId"], patch.values["saltNameIdList"]) == ("11", "111", "31")
    assert (patch.values["manufacturerId"], patch.values["dosageFormId"], patch.values["purchaseUnitId"]) == ("21", "41", "51")
    assert patch.labels["manufacturerId"] == "Cipla" and patch.labels["subSubCategoryId"] == "Analgesic"
    assert (patch.values["name"], patch.values["packing"], patch.values["gstPer"]) == ("Test Tab 650", "10", "12")
    assert "lookups/subSubGroup" in his.calls
    assert not of(reply, s.FormProgress).missing


async def test_the_sub_sub_group_needs_its_sub_group_first(engine: Orchestrator, script: Script) -> None:
    reply = await fill(engine, script, {"name": "Cough Syp", "subSubGroup": "cough"})
    patch = patch_of(reply)
    assert "subSubCategoryId" not in patch.values and "Sub Group" in reply.text


async def test_a_sub_sub_group_is_only_taken_from_the_chosen_sub_group(engine: Orchestrator, script: Script) -> None:
    reply = await fill(engine, script, {"name": "Cough Syp", "subGroup": "tablets", "subSubGroup": "cough"})
    assert "subSubCategoryId" not in patch_of(reply).values and "not in HIS" in reply.text
    script.steps = [[("set_fields", {"fields": {"subGroup": "syrups", "subSubGroup": "cough"}})], "Ok."]
    reply = await engine.handle(identity(ITEM), Request(message="syrups, cough"))
    assert (patch_of(reply).values["subCategoryId"], patch_of(reply).values["subSubCategoryId"]) == ("12", "121")


async def test_changing_the_sub_group_clears_the_sub_sub_group_that_no_longer_fits(
    engine: Orchestrator, script: Script
) -> None:
    await fill(engine, script, {"name": "Test Tab", "subGroup": "tablets", "subSubGroup": "analgesic"})
    script.steps = [[("set_fields", {"fields": {"subGroup": "syrups"}})], "Ok."]
    reply = await engine.handle(identity(ITEM), Request(message="nahi, syrups"))
    values = patch_of(reply).values
    assert values["subCategoryId"] == "12" and "subSubCategoryId" not in values
    assert "Sub-Sub Group" in " ".join(of(reply, s.FormProgress).missing)


async def test_a_name_that_fits_several_masters_is_asked_not_guessed(engine: Orchestrator, script: Script) -> None:
    reply = await fill(engine, script, {"name": "Test Tab", "manufacturer": "alkem"})
    assert "manufacturerId" not in patch_of(reply).values
    assert "Alkem Laboratories" in reply.text and "Alkem Pharma" in reply.text


async def test_a_master_that_does_not_exist_is_reported_and_not_invented(engine: Orchestrator, script: Script) -> None:
    reply = await fill(engine, script, {"name": "Test Tab", "manufacturer": "Zed Labs", "dosageForm": "tablet"})
    values = patch_of(reply).values
    assert "manufacturerId" not in values and values["dosageFormId"] == "41"
    assert "Zed Labs" in reply.text and "not in HIS" in reply.text


async def test_fixed_lists_and_flags_are_checked_in_code(engine: Orchestrator, script: Script) -> None:
    reply = await fill(engine, script, {
        "name": "Test Tab", "drugSchedule": "h1", "vedType": "vital", "itemClass": "a",
        "storageCondition": "refrigerated", "expirable": "No", "isColdChain": "Yes",
    })
    patch = patch_of(reply)
    assert (patch.values["drugSchedule"], patch.values["vedType"], patch.values["itemClass"]) == ("H1", "Vital", "A")
    assert patch.values["storageCondition"].startswith("Refrigerated")
    assert (patch.values["expirable"], patch.values["isColdChain"], patch.labels["expirable"]) == ("0", "1", "No")


async def test_a_value_outside_the_screens_rules_is_refused_in_code(engine: Orchestrator, script: Script) -> None:
    reply = await fill(engine, script, {
        "name": "Test Tab", "drugSchedule": "Z", "gstPer": "abc", "packing": "0", "snomedCode": "12ab",
    })
    values = patch_of(reply).values
    assert not {"drugSchedule", "gstPer", "packing", "snomedCode"} & set(values)
    assert reply.text.count("Drug Schedule") >= 1 and "GST" in reply.text and "Packing" in reply.text


async def test_gst_is_taken_as_a_percentage_with_or_without_the_sign(engine: Orchestrator, script: Script) -> None:
    reply = await fill(engine, script, {"name": "Test Tab", "gstPer": "12.0 %"})
    assert patch_of(reply).values["gstPer"] == "12"
    script.steps = [[("set_fields", {"fields": {"gstPer": "2.50"}})], "Ok."]
    reply = await engine.handle(identity(ITEM), Request(message="gst 2.5"))
    assert patch_of(reply).values["gstPer"] == "2.5"


async def test_the_words_of_the_request_are_not_taken_as_the_item_name(engine: Orchestrator, script: Script) -> None:
    reply = await fill(engine, script, {"name": "naya item", "manufacturer": "cipla"})
    assert "name" not in patch_of(reply).values


# ---- several salts; the strength is part of the salt ----

@pytest.fixture
def strengths(monkeypatch: pytest.MonkeyPatch) -> None:
    """HIS names a salt with its strength, so one salt can be listed twice."""
    monkeypatch.setitem(ITEM_LOOKUPS, "salt", [
        {"id": 31, "name": "Paracetamol 500 mg"}, {"id": 32, "name": "Amoxicillin"},
        {"id": 33, "name": "Paracetamol 650 mg"}, {"id": 34, "name": "Caffeine 30 mg"},
    ])

@pytest.mark.usefixtures("strengths")
async def test_several_salts_are_taken_together_in_id_order(engine: Orchestrator, script: Script) -> None:
    reply = await fill(engine, script, {"name": "Test Tab", "salt": "caffeine and amoxicillin"})
    patch = patch_of(reply)
    assert patch.values["saltNameIdList"] == "32,34"
    assert patch.labels["saltNameIdList"] == "Amoxicillin + Caffeine 30 mg"


@pytest.mark.usefixtures("strengths")
async def test_the_strength_the_user_gave_picks_the_salt(engine: Orchestrator, script: Script) -> None:
    reply = await fill(engine, script, {"name": "Test Tab", "salt": "paracetamol + caffeine", "strength": "650mg"})
    assert patch_of(reply).values["saltNameIdList"] == "33,34"


@pytest.mark.usefixtures("strengths")
async def test_a_salt_with_several_strengths_is_asked_not_guessed(engine: Orchestrator, script: Script) -> None:
    reply = await fill(engine, script, {"name": "Test Tab", "salt": "paracetamol"})
    assert "saltNameIdList" not in patch_of(reply).values
    assert "Paracetamol 500 mg" in reply.text and "Paracetamol 650 mg" in reply.text


@pytest.mark.usefixtures("strengths")
async def test_one_unknown_salt_leaves_the_whole_list_empty(engine: Orchestrator, script: Script) -> None:
    reply = await fill(engine, script, {"name": "Test Tab", "salt": "caffeine, zedol"})
    assert "saltNameIdList" not in patch_of(reply).values and "zedol" in reply.text


# ---- saving goes through HIS's prepare, and only the user's Confirm writes ----

async def test_a_complete_item_reaches_the_confirm_card_with_ids(
    engine: Orchestrator, script: Script, his: FakeHis
) -> None:
    script.steps = [[("new_item", {"fields": FULL})], [("request_save", {})], "Card check karke Confirm dabaiye."]
    reply = await engine.handle(identity(ITEM), Request(message="naya item Test Tab 650 ... save karo"))
    assert of(reply, s.ConfirmCard).action_id == "act-1"
    body = his.prepared[0]
    assert body["operation"] == "item.create" and body["recordId"] == 0
    assert body["values"]["manufacturerId"] == "21" and body["values"]["subSubCategoryId"] == "111"
    assert "manufacturer" not in body["values"]


async def test_an_incomplete_item_is_not_sent_to_his(engine: Orchestrator, script: Script, his: FakeHis) -> None:
    script.steps = [[("new_item", {"fields": {"name": "Test Tab"}})], [("request_save", {})], "Ye bharna baaki hai."]
    await engine.handle(identity(ITEM), Request(message="naya item Test Tab save karo"))
    assert not his.prepared


async def test_without_the_item_right_nothing_is_filled(engine: Orchestrator, script: Script, his: FakeHis) -> None:
    script.steps = [[("new_item", {"fields": FULL})], "Access nahi hai."]
    reply = await engine.handle(identity(), Request(message="naya item add karo"))
    assert reply.scope == "no_permission" and not [c for c in reply.commands if c.type == "patch_fields"]
    assert not any(call.startswith("lookups/") for call in his.calls)


async def test_the_item_master_opens_by_its_name_without_a_model(engine: Orchestrator, script: Script) -> None:
    for phrase in ("item master kholo", "open item master", "store item master kholo"):
        reply = await engine.handle(identity(ITEM), Request(message=phrase))
        assert next(c for c in reply.commands if c.type == "navigate").route == "store-item-master"
    script.steps = ["Aapke role mein iska access nahi hai."]  # without the right the model answers, nothing opens
    reply = await engine.handle(identity(), Request(message="item master kholo"))
    assert not reply.commands


def test_a_small_model_is_given_the_item_tools_for_an_item_question() -> None:
    topics = tool_scope.needed("naya item add karo", "", State())
    assert topics and "item" in topics
    assert tool_scope.wanted("new_item", topics) and tool_scope.wanted("open_item_screen", topics)
    assert not tool_scope.wanted("new_vendor", topics)


def test_a_small_model_is_given_the_item_tools_when_the_request_has_typing_mistakes() -> None:
    for text in ("nya itam Zorvex Test Tablet add kro", "naya itme add karo", "add itm Zorvex", "nai dawai add kro Zorvex"):
        topics = tool_scope.needed(text, "", State())
        assert topics and tool_scope.wanted("new_item", topics), text
    # a stock question about an item stays a report
    assert not tool_scope.wanted("new_item", tool_scope.needed("Cetirizine item ka stock kitna hai", "", State()))


def test_a_small_model_is_given_the_item_tools_for_a_request_typed_in_hindi() -> None:
    for text in ("नया आइटम Zorvex, ताकत 250 mg, salt Paracetamol", "नई दवा जोड़ो Calmora Syrup",
                 "आइटम मास्टर खोलो", "दवा मास्टर में Zorvex जोड़ो", "नयी दवाई add karo Zorvex"):
        topics = tool_scope.needed(text, "", State())
        assert topics and "item" in topics, text
        assert tool_scope.wanted("new_item", topics), text


# ---- the invoice hand-off: an item the bill has and Item Master lacks ----

LACKING = inv.PHARMA.model_copy(update={"lines": [
    inv.PHARMA.lines[0].model_copy(update={"name": "DOLO 650MG TAB", "pack": "15'T"}),
    inv.PHARMA.lines[1].model_copy(update={"name": "NEWMED 500MG TAB", "pack": "10x10", "hsn": "30049099", "gst_pct": "12"}),
    inv.PHARMA.lines[1].model_copy(update={"name": "ACOGUT", "pack": "15'T", "gst_pct": "5"}),
]})
RIGHTS = inv.RECEIVER | {"item.create"}


async def lacking(engine: Orchestrator, his: FakeHis, caps: frozenset[str] = RIGHTS, who: Any = None) -> Any:
    his.receipt_problems = ['No item called "NEWMED 500MG TAB" in the Medical store.', 'No item called "ACOGUT" in the Medical store.']
    return await inv.upload(engine, LACKING, caps, who)


async def test_each_item_item_master_lacks_comes_with_an_add_button(engine: Orchestrator, his: FakeHis) -> None:
    reply = await lacking(engine, his)
    assert [(o.action, o.value) for o in inv.buttons_of(reply)] == [("new_item", "NEWMED 500MG TAB"), ("new_item", "ACOGUT")]
    assert "Add item" in inv.buttons_of(reply)[0].label and "Item Master" in reply.text


async def test_without_the_item_right_there_is_no_button_and_the_old_way_is_told(engine: Orchestrator, his: FakeHis) -> None:
    reply = await lacking(engine, his, inv.RECEIVER)
    assert not [o for o in inv.buttons_of(reply) if o.action == "new_item"] and "Add New Item" in reply.text


async def test_the_add_item_button_fills_the_form_with_what_the_bill_printed(engine: Orchestrator, his: FakeHis) -> None:
    who = identity(RIGHTS)
    await lacking(engine, his, RIGHTS, who)  # the same conversation: the bill and the button are one chat
    reply = await engine.handle(who, Request(action="new_item", value="NEWMED 500MG TAB"))
    draft = (await engine.store.load(who.scope_key)).draft
    assert draft is not None and draft.module == "item"
    assert draft.values["name"] == "NEWMED 500MG TAB" and draft.values["hsnCode"] == "30049099"
    assert draft.values["gstPer"] == "12" and "strength" not in draft.values
    assert "packing" not in draft.values  # 10x10 is two numbers: never guessed
    assert "Bill se bhara" in reply.text and "Sub Group" in reply.text
    assert patch_of(reply).form_id == "storeItemMasterForm"


async def test_a_simple_pack_gives_the_packing(engine: Orchestrator, his: FakeHis) -> None:
    who = identity(RIGHTS)
    await lacking(engine, his, RIGHTS, who)
    await engine.handle(who, Request(action="new_item", value="ACOGUT"))
    draft = (await engine.store.load(who.scope_key)).draft
    assert draft is not None and draft.values["packing"] == "15" and "strength" not in draft.values


async def test_each_buttons_details_are_used_once_and_only_for_its_own_item(engine: Orchestrator, his: FakeHis) -> None:
    who = identity(RIGHTS)
    await lacking(engine, his, RIGHTS, who)
    await engine.handle(who, Request(action="new_item", value="ACOGUT"))
    state = await engine.store.load(who.scope_key)
    assert set(state.invoice_items) == {"NEWMED 500MG TAB"}
    await engine.handle(who, Request(action="new_item", value="SOMETHING ELSE"))
    draft = (await engine.store.load(who.scope_key)).draft
    assert draft is not None and draft.values["name"] == "SOMETHING ELSE" and "hsnCode" not in draft.values


async def test_a_gst_the_hospital_has_no_slab_for_is_left_for_his_to_refuse_and_shown_to_the_user(
    engine: Orchestrator, his: FakeHis
) -> None:
    who = identity(RIGHTS)
    odd = LACKING.model_copy(update={"lines": [LACKING.lines[0], LACKING.lines[1].model_copy(update={"gst_pct": "7"})]})
    his.receipt_problems = ['No item called "NEWMED 500MG TAB" in the Medical store.']
    await inv.upload(engine, odd, RIGHTS, who)
    await engine.handle(who, Request(action="new_item", value="NEWMED 500MG TAB"))
    draft = (await engine.store.load(who.scope_key)).draft
    assert draft is not None and draft.values["gstPer"] == "7"  # the bill's own figure: HIS checks slabs when preparing
