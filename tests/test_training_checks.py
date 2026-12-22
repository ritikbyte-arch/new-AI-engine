from training.seeds import names_approval
from training.writer import acceptable, must_keep


def test_a_refusal_must_give_the_real_reason() -> None:
    assert names_approval("Patient reports abhi band hain, kyunki hospital ne approve nahi kiya.")
    assert not names_approval("Aapke role mein iski permission nahi hai.")
    assert not names_approval("Ye feature hamare software mein abhi nahi hai.")
    assert not names_approval("आपके रोल में इसकी अनुमति नहीं है।")


def test_a_rewrite_keeps_every_name_and_number() -> None:
    original = ["XYZ vendor ka number 9829088888 kar do"]
    assert acceptable(original, ["xyz vendor ka no. 9829088888 kardo"]) == ["xyz vendor ka no. 9829088888 kardo"]
    assert acceptable(original, ["vendor ka number badlo"]) is None
    assert acceptable(original, ["a", "b"]) is None
    assert "9829088888" in must_keep(original)


from pydantic_ai.models.function import FunctionModel

from app.core.settings import Settings
from app.orchestration.orchestrator import Orchestrator, Request
from app.orchestration.state import MemoryStore
from app.persistence.audit import Audit
from tests.conftest import Script, identity
from training.export import held_out, usable
from training.recorder import RecordingModel
from training.render import render_answer, render_prompt, tool_json
from training.world import World

TOOL = {"name": "list_vendors", "description": "List <vendors> & more.",
        "parameters": {"type": "object", "properties": {"status": {"type": "string", "default": ""}}}}


def test_the_tool_list_is_shown_only_when_the_user_spoke_last() -> None:
    asked = render_prompt("SYS", [{"role": "user", "content": "vendor list"}], [TOOL])
    assert '"name":"list_vendors"' in asked and asked.endswith("<|start_header_id|>assistant<|end_header_id|>\n\n")
    after = render_prompt("SYS", [{"role": "user", "content": "vendor list"},
                                  {"role": "assistant", "content": "", "tool_calls": [{"name": "list_vendors", "arguments": {}}]},
                                  {"role": "tool", "content": "3 vendors"}], [TOOL])
    assert '"name":"list_vendors"' not in after and "<|start_header_id|>ipython<|end_header_id|>\n\n3 vendors" in after
    assert 'tool calling capabilities' in after  # the system part still announces tools


def test_prompts_and_answers_are_written_the_way_ollama_writes_them() -> None:
    assert "List \\u003cvendors\\u003e \\u0026 more." in tool_json(TOOL)
    assert '"default":""' in tool_json(TOOL) and '"required"' not in tool_json(TOOL)
    call = {"tool_calls": [{"name": "set_fields", "arguments": {"naam": "वेंडर"}}], "content": ""}
    assert render_answer(call) == '{"name": "set_fields", "parameters": {"naam":"वेंडर"}}<|eot_id|>'
    assert render_answer({"content": "Neeche list hai."}) == "Neeche list hai.<|eot_id|>"


def test_every_rewrite_of_a_question_lands_on_the_same_side_of_the_split() -> None:
    assert [held_out(f"c{i}") for i in range(50)] == [held_out(f"c{i}") for i in range(50)]
    assert 0 < sum(held_out(f"s{i}") for i in range(400)) < 120  # about 15 percent


def test_a_retried_or_empty_request_is_not_taught() -> None:
    tools = [{"name": "list_vendors"}]
    good = {"answer": {"content": "", "tool_calls": [{"name": "list_vendors"}]}, "tools": tools}
    assert usable(good)
    assert not usable({**good, "retried": True})
    assert not usable({"answer": {"content": " "}, "tools": tools})
    assert not usable({"answer": {"content": "", "tool_calls": [{"name": "invented_tool"}]}, "tools": tools})


async def test_the_recorder_keeps_what_the_model_saw_and_answered() -> None:
    script, log = Script(), []
    script.steps = [[("list_vendors", {})], "Neeche list hai."]
    world = World("local")
    audit = Audit("sqlite+aiosqlite:///:memory:")
    await audit.start()
    http = world.client()
    engine = Orchestrator(Settings(_env_file=None, scope_tools=True), MemoryStore(), audit, http,
                          lambda _h: RecordingModel(FunctionModel(script.respond), log))
    await engine.handle(identity(), Request(message="vendor list dikhao"))
    await http.aclose()
    assert [e["answer"].get("tool_calls", [{}])[0].get("name") for e in log] == ["list_vendors", None]
    assert log[0]["messages"][-1]["role"] == "user" and log[1]["messages"][-1]["role"] == "tool"
    assert 0 < len(log[0]["tools"]) < 28 and log[0]["system"]


def test_patient_reports_are_approved_only_for_the_named_model() -> None:
    assert {d["approvedProvider"] for d in World("anthropic").datasets_extra} == {"anthropic"}
    assert {d["approvedProvider"] for d in World().datasets_extra} == {""}


def test_order_seeds_get_other_item_names_and_other_seeds_are_untouched() -> None:
    import random

    from training.world import vary_items

    turns = ["DOLO 650MG TAB, DOLO 1000MG TAB\niska PO bana do"]
    varied = vary_items(turns, random.Random("po1#1"))
    assert varied != turns and "iska PO bana do" in varied[0]
    assert vary_items(["vendor list dikhao"], random.Random(1)) == ["vendor list dikhao"]
