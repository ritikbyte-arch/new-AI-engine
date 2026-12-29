from sqlalchemy import select

from app.orchestration.orchestrator import Orchestrator, Request
from app.persistence.audit import AuditRow
from app.responses import schemas as s
from tests.conftest import Script, identity
from tests.fake_his import FakeHis, gstin


def of[T](reply: s.AssistantReply, kind: type[T]) -> T:
    return next(c for c in reply.components if isinstance(c, kind))


async def say(engine: Orchestrator, text: str, **kwargs: object) -> s.AssistantReply:
    return await engine.handle(identity(**kwargs), Request(message=text))  # type: ignore[arg-type]


async def test_search_shows_record_and_masks_phone(engine: Orchestrator, script: Script) -> None:
    script.steps = [[("search_vendor", {"name": "XYZ"})], "Details neeche hain."]
    reply = await say(engine, "XYZ vendor ki details dikhao")
    assert of(reply, s.RecordCard).title == "XYZ Medical Agency"
    assert "9829011111" not in script.seen[-1], "phone must not reach the model"
    assert "[PHONE_" in script.seen[-1]


async def test_similar_names_give_pick_list(engine: Orchestrator, script: Script) -> None:
    script.steps = [[("search_vendor", {"name": "Sharma"})], "Kaunsa wala?"]
    reply = await say(engine, "sharma ji ka vendor")
    assert len(of(reply, s.PickList).options) == 2


async def test_create_in_any_order_resolves_city_and_never_saves(
    engine: Orchestrator, script: Script, his: FakeHis
) -> None:
    script.steps = [
        [("new_vendor", {"fields": {"vendorName": "Nova Pharma", "city": "jaipur", "creditDays": "30"}})],
        "Baaki details bataiye.",
    ]
    reply = await say(engine, "Nova Pharma naam ka vendor Jaipur mein add karo, credit 30 din")
    progress = of(reply, s.FormProgress)
    assert progress.missing == ["Contact Number", "Drug Licence No.", "GSTIN Number"]
    patch = next(c for c in reply.commands if c.type == "patch_fields")
    assert (patch.values["stateId"], patch.values["districtId"], patch.values["cityId"]) == ("8", "81", "811")
    assert not his.prepared

    script.steps = [[("set_fields", {"fields": {"creditDays": "45"}})], "45 din kar diya."]
    reply = await say(engine, "nahi 45 kar do")
    patch = next(c for c in reply.commands if c.type == "patch_fields")
    assert patch.values["creditDays"] == "45" and patch.values["vendorName"] == "Nova Pharma"

    script.steps = [
        [("set_fields", {"fields": {"contactNo": "[PHONE_1]", "dlno": "RJ-20B-1", "gstinNo": gstin()}})],
        [("request_save", {})],
        "Card check karke Confirm dabaiye.",
    ]
    reply = await say(engine, f"number 9829055555, DL RJ-20B-1, GSTIN {gstin()}")
    assert of(reply, s.ConfirmCard).action_id == "act-1"
    assert his.prepared[0]["values"]["contactNo"] == "9829055555"
    assert "actions/confirm" not in str(his.calls)


async def test_update_carries_record_version(engine: Orchestrator, script: Script, his: FakeHis) -> None:
    script.steps = [
        [("change_vendor", {"vendor": "XYZ", "fields": {"contactNo": "[PHONE_1]"}})],
        [("request_save", {})],
        "Card dekhiye.",
    ]
    await say(engine, "XYZ ka number 9829099999 kar do")
    prepared = his.prepared[0]
    assert (prepared["operation"], prepared["recordId"]) == ("vendor.update", 101)
    assert prepared["expectedVersion"] == "v101"


async def test_bad_value_is_refused_by_code(engine: Orchestrator, script: Script) -> None:
    script.steps = [[("new_vendor", {"fields": {"gstinNo": "08ABCDE1234F1Z0X"}})], "GSTIN dobara bataiye."]
    reply = await say(engine, "naya vendor, gstin 08ABCDE1234F1Z0X")
    assert "GSTIN Number" in of(reply, s.FormProgress).missing


async def test_unknown_city_is_never_invented(engine: Orchestrator, script: Script) -> None:
    script.steps = [[("new_vendor", {"fields": {"city": "Atlantis"}})], "City nahi mili."]
    reply = await say(engine, "naya vendor Atlantis mein")
    patch = next(c for c in reply.commands if c.type == "patch_fields")
    assert "cityId" not in patch.values


async def test_no_permission_blocks_tool_and_his(engine: Orchestrator, script: Script, his: FakeHis) -> None:
    script.steps = [[("new_vendor", {"fields": {"vendorName": "A"}})], "Aapke paas access nahi hai."]
    reply = await say(engine, "vendor add karo", caps=frozenset({"vendor.read"}))
    assert reply.scope == "no_permission" and not reply.commands and not his.calls


async def test_off_topic_uses_fixed_reply(engine: Orchestrator, script: Script) -> None:
    script.steps = [[("decline", {"kind": "off_topic", "language": "hinglish"})], "India jeet gaya!"]
    reply = await say(engine, "aaj cricket score kya hai")
    assert reply.scope == "off_topic" and reply.text.startswith("Main sirf")


async def test_his_down_is_not_reported_as_not_found(
    engine: Orchestrator, script: Script, his: FakeHis
) -> None:
    his.fail = 503
    script.steps = [[("search_vendor", {"name": "XYZ"})], "Nahi mila."]
    reply = await say(engine, "XYZ dikhao")
    assert reply.scope == "temporary_failure" and "load nahi" in reply.text


async def test_an_outage_message_is_never_shown_to_the_model_as_its_own_answer(
    engine: Orchestrator, script: Script
) -> None:
    """Seen live: the model was back, but it read "AI abhi busy hai" in the recent turns and gave that as its answer."""
    working = engine.model_factory

    def offline(_hosp: int) -> None:
        raise TimeoutError

    engine.model_factory = offline  # type: ignore[assignment]
    down = await say(engine, "Vendor list dikhao")
    assert down.scope == "temporary_failure" and "jawab nahi de raha" in down.text
    engine.model_factory = working
    script.steps = ["Vendor Master mein list milegi."]
    assert (await say(engine, "Vendor list dikhao")).text.startswith("Vendor Master")
    assert "jawab nahi de raha" not in script.seen[-1] and "Recent turns" not in script.seen[-1]


async def test_guard_replaces_invented_numbers_and_false_success(
    engine: Orchestrator, script: Script
) -> None:
    script.steps = ["XYZ ka number 9000000001 hai."]
    assert "9000000001" not in (await say(engine, "XYZ ka number?")).text
    script.steps = ["Vendor save ho gaya."]
    assert "save ho gaya" not in (await say(engine, "haan save karo")).text


async def test_pick_button_skips_the_model(engine: Orchestrator, script: Script) -> None:
    reply = await engine.handle(identity(), Request(action="show_vendor", value="102"))
    assert of(reply, s.RecordCard).title == "Sharma Medicals" and not script.seen


async def test_drafts_park_and_resume(engine: Orchestrator, script: Script) -> None:
    script.steps = [[("new_vendor", {"fields": {"vendorName": "Nova Pharma"}})], "Ok."]
    await say(engine, "Nova Pharma add karo")
    script.steps = [[("change_vendor", {"vendor": "XYZ", "fields": {}})], "Ok."]
    await say(engine, "purana XYZ dikhao")
    script.steps = [[("resume_draft", {"name": "Nova"})], "Ok."]
    reply = await say(engine, "naya wala complete karo")
    patch = next(c for c in reply.commands if c.type == "patch_fields")
    assert patch.values["vendorName"] == "Nova Pharma" and patch.mode == "create"


async def test_state_is_not_shared_between_conversations(engine: Orchestrator, script: Script) -> None:
    script.steps = [[("new_vendor", {"fields": {"vendorName": "Nova"}})], "Ok."]
    await say(engine, "add Nova", conversation="a")
    script.steps = [[("set_fields", {"fields": {"creditDays": "5"}})], "Kaunsa form?"]
    assert not (await say(engine, "credit 5", conversation="b")).commands


async def test_audit_has_no_raw_identifiers(engine: Orchestrator, script: Script) -> None:
    script.steps = ["Theek hai."]
    await say(engine, "mera number 9829012345 aur mail a@b.com hai")
    async with engine.audit.session() as session:
        rows = (await session.execute(select(AuditRow))).scalars().all()
    stored = " ".join(r.detail for r in rows)
    assert rows and "9829012345" not in stored and "a@b.com" not in stored
