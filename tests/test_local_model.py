"""Guards for weak (local) models: no false success, no function names, fewer tools, "save" without a model."""

import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from app.agents.guard import check_reply
from app.orchestration.orchestrator import Orchestrator, Request
from tests.conftest import Script, identity


@pytest.mark.parametrize(
    "text",
    [
        "You have updated the vendor 'sajan'. Their new mobile number is [PHONE_3].",
        "I have added the new rack.",
        "The vendor has been successfully updated.",
        "Vendor ka number update ho gaya hai.",
        "Maine save kar diya hai.",
    ],
)
def test_a_claimed_change_is_never_shown(text: str) -> None:
    assert check_reply(text, []) == "claims_save"


@pytest.mark.parametrize(
    "text",
    [
        "Call the 'request_save' function if you want to save these changes.",
        "set_fields se number badal sakte hain.",
    ],
)
def test_function_names_are_never_shown(text: str) -> None:
    assert check_reply(text, []) == "tool_name"


@pytest.mark.parametrize(
    "text",
    [
        "Nothing was changed. Press Confirm on the card.",
        "Once you have added the vendor, press Confirm.",
        "Form mein number set kar diya hai. Confirm dabaiye.",
    ],
)
def test_honest_replies_pass(text: str) -> None:
    assert check_reply(text, []) == ""


async def ask(engine: Orchestrator, text: str):
    return await engine.handle(identity(), Request(message=text))


async def test_yes_shows_the_confirm_card_without_a_model(engine: Orchestrator, script: Script) -> None:
    script.steps = [[("new_rack", {"fields": {}})], "Rack code bataiye."]
    caps = frozenset({"rack.read", "rack.create"})
    await engine.handle(identity(caps=caps), Request(message="naya rack jodo"))
    state = await engine.store.load(identity(caps=caps).scope_key)
    assert state.draft
    state.draft.values.update({f.key: "R-9" for f in state.draft.spec.fields if f.required})
    await engine.store.save(identity(caps=caps).scope_key, state)
    script.seen.clear()
    reply = await engine.handle(identity(caps=caps), Request(message="yes"))
    assert not script.seen, "no model call"
    assert any(c.type == "confirm_card" for c in reply.components)
    assert "Confirm" in reply.text


async def test_a_claimed_change_is_replaced_with_the_truth(engine: Orchestrator, script: Script) -> None:
    script.steps = ["You have updated the vendor."]
    reply = await ask(engine, "number badlo")
    assert "updated" not in reply.text
    assert "save nahi hua" in reply.text


async def tools_sent(engine: Orchestrator, message: str) -> set[str]:
    sent: set[str] = set()

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        sent.update(tool.name for tool in info.function_tools)
        return ModelResponse(parts=[TextPart("ok")])

    engine.model_factory = lambda _hosp: FunctionModel(respond)
    await ask(engine, message)
    return sent


async def test_a_local_model_gets_only_the_tools_for_the_topic(engine: Orchestrator) -> None:
    everything = await tools_sent(engine, "vendor list dikhao")
    assert "new_rack" in everything, "a cloud model keeps every tool"
    engine.providers.save(1, "local", "small", "", "http://localhost:11434/v1")
    engine.providers.use(1, "local")
    local = await tools_sent(engine, "vendor list dikhao")
    assert {"list_vendors", "search_vendor", "change_vendor", "decline", "search_help"} <= local
    assert not {"new_rack", "search_manufacturer"} & local
    assert len(local) <= len(everything) * 0.55  # open_screen is always offered, so a little over half
    assert await tools_sent(engine, "XYZ ki details") == everything, "an unclear topic keeps every tool"


@pytest.mark.parametrize(
    "text",
    [
        '{"name": "vendor_details", "parameters": {"vendorName": "Lucknow"}}',
        'User: update their mobile no.\n\n{"name": "update_contact_number", "parameters": {"phone": "98"}}',
    ],
)
def test_a_tool_call_written_as_text_is_never_shown(text: str) -> None:
    assert check_reply(text, []) == "tool_name"


async def test_a_leaked_tool_call_is_not_called_a_save_problem(engine: Orchestrator, script: Script) -> None:
    script.steps = ['{"name": "vendor_details", "parameters": {}}'] * 2  # the retry leaks too
    reply = await ask(engine, "inactive vendors dikhao")
    assert "name" not in reply.text and "save" not in reply.text
    assert "saaf" in reply.text, "asks the user to rephrase"


async def test_the_tool_filter_can_be_forced_for_any_model(engine: Orchestrator) -> None:
    """Training data is written by a cloud model that must see what the small local model will see."""
    everything = await tools_sent(engine, "vendor list dikhao")
    engine.settings.scope_tools = True
    assert await tools_sent(engine, "vendor list dikhao") < everything


@pytest.mark.parametrize(
    "text",
    [
        '{"name": "stockReceiving", "parameters": {"vendor":"Sharma Medicals","invoiceNo":"INV-42"}}',
        '{"name": "lowStock", "parameters": {"group":"reorderLevel","threshold":0}}',
    ],
)
def test_a_tool_call_with_a_made_up_camel_case_name_is_never_shown(text: str) -> None:
    """Live chat 2026-12-21: the guard only knew lower-case names, so these reached the user."""
    assert check_reply(text, []) == "tool_name"


async def test_a_tool_call_written_as_text_is_retried_once_and_then_acts(
    engine: Orchestrator, script: Script
) -> None:
    from tests.test_receiving import RECEIVER, SAID, receipt

    script.steps = [
        '{"name": "stockReceiving", "parameters": {"vendor": "Sharma Medicals"}}',
        [receipt()],
        "Stock Receiving screen par bhar diya. Check karke Save Draft dabaiye.",
    ]
    reply = await engine.handle(identity(RECEIVER), Request(SAID))
    assert "stockReceiving" not in reply.text
    assert any(c.type == "navigate" and c.route == "stock-receiving" for c in reply.commands)


async def test_a_function_name_typed_as_the_answer_is_also_retried_once(
    engine: Orchestrator, script: Script, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.test_reports import REPORTER

    monkeypatch.setattr("app.orchestration.lay_reports.ENABLED", False)  # this is about the model's text

    script.steps = [
        'run_report(dataset="lowStock")',
        [("run_report", {"dataset": "purchaseOrder"})],
        "Neeche table dekhiye.",
    ]
    reply = await engine.handle(REPORTER, Request("reorder lvl se nichhe kon sa maal hai"))
    assert "run_report" not in reply.text and reply.components


async def test_a_report_call_written_as_text_with_made_up_arguments_still_runs_the_report(
    engine: Orchestrator, script: Script, his: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Live chat 2026-12-21: the model wrote run_report as JSON with group/threshold/date, which the tool does not take."""
    from tests.test_reports import REPORTER

    monkeypatch.setattr("app.orchestration.lay_reports.ENABLED", False)  # this is about the model's text

    leak = '{"name": "run_report", "parameters": {"dataset":"purchaseOrder","group":"item","threshold":"0"}}'
    script.steps = [leak, leak]  # the retry leaks too
    reply = await engine.handle(REPORTER, Request("reorder lvl se nichhe kon sa maal hai"))
    assert any(c.type == "table" for c in reply.components)
    assert "run_report" not in reply.text and "dataset" not in reply.text


async def test_a_leaked_call_to_any_other_tool_is_not_run(engine: Orchestrator, script: Script, his: object) -> None:
    leak = '{"name": "request_save", "parameters": {}}'
    script.steps = [leak, leak]
    reply = await engine.handle(identity(), Request("save karo"))
    assert reply.components == [] or all(c.type != "confirm_card" for c in reply.components)
