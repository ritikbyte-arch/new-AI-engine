"""What the export keeps: today's system prompt, no reply about the wrong report, no stock sentence hundreds of times."""

from typing import Any

from app.orchestration.orchestrator import INSTRUCTIONS
from training.export import MAX_SAME_TEXT, current_system, held_out, spread, wrong_report

OLD = INSTRUCTIONS.replace(
    "- The user only wants to go to a screen (even with typos): call open_screen, or open_<vendor|manufacturer|rack|item>_screen.\n"
    "  Never answer \"cannot open\" for a screen that is in open_screen's list.\n", "")


def _sample(dataset: str, result: str) -> dict[str, Any]:
    return {"messages": [
        {"role": "user", "content": "kam stock wali dawai"},
        {"role": "assistant", "content": "", "tool_calls": [{"name": "run_report", "arguments": {"dataset": dataset}}]},
        {"role": "tool", "name": "run_report", "content": result}], "answer": {"content": "List sahi nahi aayi."}}


def test_an_old_prompt_is_brought_up_to_date_and_a_new_one_is_untouched() -> None:
    assert OLD != INSTRUCTIONS
    assert current_system(OLD + "\nContext: x") == INSTRUCTIONS + "\nContext: x"
    assert current_system(INSTRUCTIONS) == INSTRUCTIONS


def test_a_reply_to_another_report_than_the_one_asked_is_dropped() -> None:
    assert wrong_report(_sample("lowStock", "Purchase orders: 3 matching rows"))
    assert not wrong_report(_sample("purchaseOrder", "Purchase orders: 3 matching rows"))
    assert not wrong_report(_sample("lowStock", "No rows match. Say so."))
    assert not wrong_report({"messages": [{"role": "user", "content": "x"}], "answer": {"content": "y"}})


def test_one_stock_sentence_is_capped_but_every_question_and_call_stays_varied() -> None:
    rows = [{"kind": "text", "completion": "Draft bhar diya hai.", "seed": f"s{i % 100}", "prompt": str(i)} for i in range(500)]
    calls = [{"kind": "tool_call", "completion": "{}", "seed": "c", "prompt": f"c{i}"} for i in range(500)]
    kept = spread([*rows, *calls])
    texts = [r for r in kept if r["kind"] == "text"]
    assert len(texts) == MAX_SAME_TEXT and len(kept) - len(texts) == 500  # a call is the thing to learn: never capped
    assert len({r["seed"] for r in texts}) == min(MAX_SAME_TEXT, 100)  # one of each scenario before a second of any
    assert spread([*rows, *calls]) == kept  # the same every time


def test_a_question_and_its_twins_are_held_out_together() -> None:
    for dataset in ("opdPatient", "labTest", "ipdBill", "admittedPatient"):
        for i in range(10):
            sides = {held_out(f"flow-v41-patoff-{dataset}{i}"), held_out(f"flow-v5-patok-{dataset}{i}-"), held_out(f"flow-v5-patoff-{dataset}{i}-")}
            assert len(sides) == 1
