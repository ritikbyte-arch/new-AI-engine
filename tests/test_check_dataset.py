"""The audit must find what it claims to look for; its first version compared "User: ..." with "..." and found no leak."""

from training.check_dataset import audit, last_question
from training.render import EOT, HEAD


def _row(words: str, answer: str, kind: str = "text", seed: str = "a") -> dict[str, str]:
    return {"prompt": f"{HEAD.format('user')}\n\ntools\n\n<context>x</context>\nUser: {words}{EOT}{HEAD.format('assistant')}\n\n",
            "completion": answer + EOT, "kind": kind, "seed": seed}


def test_the_users_words_are_found_after_the_context() -> None:
    assert last_question(_row("vendor dikhao", "x")["prompt"]) == "vendor dikhao"


def test_a_test_question_in_training_is_found() -> None:
    assert "test question in training" in audit([_row("Vendor Dikhao", "ok")], [{"id": "g1", "turns": ["vendor dikhao"]}])[1]


def test_hindi_letters_in_a_call_and_an_unoffered_tool_are_found() -> None:
    faults = audit([_row("x", '{"name": "search_vendor", "parameters": {"name":"शर्मा"}}', "tool_call")], [])[1]
    assert {"Hindi letters sent to HIS", "tool not offered"} <= set(faults)


def test_an_invoice_value_the_text_does_not_hold_is_found() -> None:
    assert "invoice value not in the text" in audit([_row("PRIYA PHARMA", '{"vendor_name":"PRIYA PHARMA","invoice_no":"77"}', "extract")], [])[1]
