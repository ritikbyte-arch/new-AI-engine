"""The second master (Manufacturer) runs on the same engine, from its config file alone."""

import pytest

from app.forms.module import Module, modules
from app.orchestration.orchestrator import Orchestrator, Request
from app.responses import schemas as s
from scripts.new_module import draft
from tests.conftest import Script, identity
from tests.fake_his import PLACES, FakeHis
from tests.test_flow import of

CAPS = frozenset({"manufacturer.read", "manufacturer.create", "manufacturer.update"})


def test_registry_loads_both_modules() -> None:
    assert {"vendor", "manufacturer"} <= set(modules())


async def test_manufacturer_create_reaches_confirm_card(
    engine: Orchestrator, script: Script, his: FakeHis
) -> None:
    script.steps = [
        [("new_manufacturer", {"fields": {"manufacturerName": "Nova Labs", "shortCode": "NL"}})],
        [("request_save", {})],
        "Card check karke Confirm dabaiye.",
    ]
    reply = await engine.handle(identity(caps=CAPS), Request(message="naya manufacturer Nova Labs, code NL"))
    patch = next(c for c in reply.commands if c.type == "patch_fields")
    assert (patch.form_id, patch.values["manufacturerName"]) == ("manufacturerForm", "Nova Labs")
    assert next(c for c in reply.commands if c.type == "navigate").route == "medical-store-master?tab=manufacturer"
    assert of(reply, s.ConfirmCard).action_id == "act-1"
    assert his.prepared[0]["operation"] == "manufacturer.create"


async def test_manufacturer_search_and_update(engine: Orchestrator, script: Script, his: FakeHis) -> None:
    script.steps = [[("search_manufacturer", {"name": "cipla company"})], "Details neeche hain."]
    reply = await engine.handle(identity(caps=CAPS), Request(message="cipla company ki detail"))
    assert of(reply, s.RecordCard).title == "Cipla"

    script.steps = [
        [("change_manufacturer", {"manufacturer": "", "fields": {"shortCode": "CPL"}})],
        [("request_save", {})],
        "Card dekhiye.",
    ]
    await engine.handle(identity(caps=CAPS), Request(message="iska short code CPL karo"))
    prepared = his.prepared[0]
    assert (prepared["operation"], prepared["recordId"], prepared["expectedVersion"]) == (
        "manufacturer.update",
        201,
        "m201",
    )


async def test_manufacturer_needs_its_own_permission(
    engine: Orchestrator, script: Script, his: FakeHis
) -> None:
    script.steps = [[("search_manufacturer", {"name": "Cipla"})], "Access nahi hai."]
    reply = await engine.handle(identity(), Request(message="cipla dikhao"))
    assert reply.scope == "no_permission" and "records/manufacturer" not in his.calls


async def test_repeating_new_does_not_lose_the_draft(engine: Orchestrator, script: Script) -> None:
    script.steps = [[("new_vendor", {"fields": {"vendorName": "Zed Health"}})], "Baaki bataiye."]
    await engine.handle(identity(), Request(message="add new vendor Zed Health"))
    script.steps = [[("new_vendor", {"fields": {"address": "MI Road"}})], "Baaki bataiye."]
    reply = await engine.handle(identity(), Request(message="address MI Road"))
    patch = next(c for c in reply.commands if c.type == "patch_fields")
    assert (patch.values["vendorName"], patch.values["address"]) == ("Zed Health", "MI Road")


async def test_a_different_name_starts_a_new_draft(engine: Orchestrator, script: Script) -> None:
    script.steps = [[("new_vendor", {"fields": {"vendorName": "Zed Health", "dlno": "A-1"}})], "Ok."]
    await engine.handle(identity(), Request(message="add vendor Zed Health"))
    script.steps = [[("new_vendor", {"fields": {"vendorName": "Om Labs"}})], "Ok."]
    reply = await engine.handle(identity(), Request(message="add vendor Om Labs"))
    patch = next(c for c in reply.commands if c.type == "patch_fields")
    assert patch.values["vendorName"] == "Om Labs" and "dlno" not in patch.values


async def test_reply_cannot_point_at_a_confirm_card_that_is_not_there(
    engine: Orchestrator, script: Script
) -> None:
    script.steps = [
        [("new_vendor", {"fields": {"vendorName": "Zed Health"}})],
        "Card open kar diya hai, Confirm button dabaiye.",
    ]
    reply = await engine.handle(identity(), Request(message="add vendor Zed Health"))
    assert "Confirm" not in reply.text and "Contact Number" in reply.text


def test_generator_output_is_loadable_and_disabled() -> None:
    source = """
    public class CreateUpdateSaltNameMasterRequest
    {
        public int SaltNameId { get; set; } = 0;

        [Required(ErrorMessage = "x")]
        [StringLength(256, ErrorMessage = "y")]
        public string SaltName { get; set; }

        [Required]
        public int IsActive { get; set; } = 1;
    }
"""
    module = Module.model_validate(draft(source, "CreateUpdateSaltNameMasterRequest", "saltName"))
    assert not module.enabled and module.id_field == "saltNameId"
    assert [(f.key, f.required, f.max_length) for f in module.fields] == [
        ("saltName", True, 256),
        ("isActive", True, 500),
    ]


async def test_rack_create_reaches_confirm_card(engine: Orchestrator, script: Script, his: FakeHis) -> None:
    script.steps = [
        [("new_rack", {"fields": {"rackCode": "B-07", "location": "Fridge"}})],
        [("request_save", {})],
        "Card check karke Confirm dabaiye.",
    ]
    caps = frozenset({"rack.read", "rack.create", "rack.update"})

    reply = await engine.handle(identity(caps=caps), Request(message="naya rack B-07 fridge mein"))

    patch = next(c for c in reply.commands if c.type == "patch_fields")
    assert (patch.form_id, patch.values["rackCode"]) == ("rackForm", "B-07")
    assert next(c for c in reply.commands if c.type == "navigate").route == "medical-store-master?tab=rack"
    assert his.prepared[0]["operation"] == "rack.create"


async def test_several_city_matches_still_fill_the_levels_they_share(
    engine: Orchestrator, script: Script, monkeypatch: pytest.MonkeyPatch
) -> None:
    offices = [{"id": 913, "name": "Sigra SO Varanasi"}, {"id": 914, "name": "Lanka SO Varanasi"}]
    monkeypatch.setitem(PLACES["cities"], 91, offices)
    where = {"state": "Uttar Pradesh", "district": "Varanasi", "city": "Varanasi"}
    script.steps = [[("new_vendor", {"fields": {"vendorName": "Zed Health", **where}})], "City chuniye."]
    reply = await engine.handle(identity(), Request(message="add vendor Zed Health, Varanasi UP"))
    patch = next(c for c in reply.commands if c.type == "patch_fields")
    assert (patch.values["stateId"], patch.values["districtId"]) == ("9", "91")
    assert "cityId" not in patch.values  # the user picks the city
    assert len(of(reply, s.PickList).options) == 2


async def test_a_field_named_by_its_screen_label_is_not_dropped(engine: Orchestrator, script: Script) -> None:
    # a small model writes the label ("drugLicenceNo") where the argument is "dlno"
    said = {"vendorName": "Zed Health", "drugLicenceNo": "A-1"}
    script.steps = [[("new_vendor", {"fields": said})], "Baaki bataiye."]
    reply = await engine.handle(identity(), Request(message="add vendor Zed Health, drug licence A-1"))
    patch = next(c for c in reply.commands if c.type == "patch_fields")
    assert patch.values["dlno"] == "A-1"


async def test_after_a_fill_the_reply_is_written_from_the_form(engine: Orchestrator, script: Script) -> None:
    claim = "Draft ban gaya: city Jaipur bhi set ho gayi hai."
    script.steps = [[("new_vendor", {"fields": {"vendorName": "Zed Health", "pincode": "12"}})], claim]
    reply = await engine.handle(identity(), Request(message="naya vendor Zed Health add karo, pincode 12"))
    assert "city Jaipur" not in reply.text
    assert "save nahi hua" in reply.text and "City" in reply.text  # listed as still empty
    assert "PinCode is 6 digits" in reply.text  # what was rejected is still said


async def test_the_form_reply_follows_the_users_language(engine: Orchestrator, script: Script) -> None:
    script.steps = [[("new_vendor", {"fields": {"vendorName": "Zed Health"}})], "Done."]
    reply = await engine.handle(identity(), Request(message="please add a new vendor called Zed Health"))
    assert "Nothing is saved yet" in reply.text and "Still empty:" in reply.text
