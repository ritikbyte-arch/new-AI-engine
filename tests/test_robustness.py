"""Faults found in the live critical-question run (2026-12-21): each one was a wrong or false answer."""

import pytest

from app.orchestration import small_talk
from app.orchestration.orchestrator import Orchestrator, Request
from app.responses import schemas as s
from tests.conftest import Script, identity
from tests.fake_his import FakeHis

ADMISSION = frozenset({"ipdAdmission.create"})


@pytest.mark.parametrize("hello", ["hello", "Hi", "namaste", "नमस्ते", "good morning"])
async def test_a_greeting_gets_a_greeting_without_the_model(engine: Orchestrator, script: Script, hello: str) -> None:
    reply = await engine.handle(identity(), Request(hello))

    assert script.seen == [] and reply.scope == "supported"
    assert "software ke kaam mein madad kar sakta hoon" not in reply.text and "decline" not in reply.text.lower()
    assert any(isinstance(c, s.Buttons) for c in reply.components)


async def test_admit_now_with_no_details_opens_the_admission_screen_and_asks(
    engine: Orchestrator, script: Script
) -> None:
    reply = await engine.handle(identity(ADMISSION), Request("emergency hai, patient ko abhi admit karo"))

    assert script.seen == []
    assert [(c.type, c.route) for c in reply.commands] == [("navigate", "ipd-admission")]
    assert "doctor" in reply.text and "bed" in reply.text


async def test_admit_with_details_or_a_how_question_still_goes_to_the_model(
    engine: Orchestrator, script: Script
) -> None:
    for words in ("Dr Sharma ke under deluxe me admit karo", "admission kaise karte hain"):
        script.steps = ["Ok."]
        await engine.handle(identity(ADMISSION), Request(words))
        assert script.seen, words
        script.seen.clear()


async def test_two_vendors_in_one_change_asks_which_instead_of_filling_one(
    engine: Orchestrator, script: Script, his: FakeHis
) -> None:
    change = {"contactNo": "[PHONE_1]"}
    script.steps = [
        [("change_vendor", {"vendor": "Sharma Medicals", "fields": change}),
         ("change_vendor", {"vendor": "Sharma Surgicals", "fields": change})],
        "Vendor form mein bhar diya hai.",
    ]

    reply = await engine.handle(
        identity(), Request("Sharma Medicals aur Sharma Surgicals dono mein se kiska number 9829011111 kar do")
    )

    assert not any(c.type == "patch_fields" for c in reply.commands)
    assert (await engine.store.load(identity().scope_key)).draft is None
    assert "Sharma Medicals" in reply.text and "Sharma Surgicals" in reply.text
    assert his.prepared == []


async def test_a_reply_that_says_the_form_was_filled_when_it_was_not_is_replaced(
    engine: Orchestrator, script: Script
) -> None:
    script.steps = [[("search_vendor", {"name": "XYZ"})], "Form bhar diya hai, abhi save nahi hua."]

    reply = await engine.handle(identity(), Request("ek hi vendor do baar add ho gaya hai, duplicate hata do"))

    assert "bhar diya" not in reply.text


async def test_several_steps_in_one_message_do_the_first_and_list_the_rest(
    engine: Orchestrator, script: Script
) -> None:
    script.steps = [[("list_vendors", {})], "Neeche list hai."]

    reply = await engine.handle(
        identity(), Request("vendor list dikhao phir XYZ ka credit 40 kar do phir naya rack banao A-77")
    )

    assert not any("A-77" in seen or "credit 40" in seen for seen in script.seen)
    assert "XYZ ka credit 40 kar do" in reply.text and "naya rack banao A-77" in reply.text


def test_only_real_step_words_split_a_message() -> None:
    assert small_talk.first_step("phir se vendor list dikhao") == ("phir se vendor list dikhao", [])
    assert small_talk.first_step("rack A-1 banao then XYZ dikhao") == ("rack A-1 banao", ["XYZ dikhao"])
    assert small_talk.first_step("aaj ka collection") == ("aaj ka collection", [])
    assert small_talk.first_step("list dikhao phir ok") == ("list dikhao phir ok", [])  # a lone word is not a step


async def test_cancelling_a_draft_says_so_plainly(engine: Orchestrator, script: Script) -> None:
    script.steps = [[("new_vendor", {"fields": {"vendorName": "ABC Traders"}})], "Ok."]
    await engine.handle(identity(), Request("naya vendor ABC Traders"))
    script.steps = [[("cancel_task", {})], "Theek hai, maine wala draft cancel kar diya hai."]

    reply = await engine.handle(identity(), Request("pehle wala undo kar do"))

    assert "wala" not in reply.text and "cancel" in reply.text.lower() and "save" in reply.text.lower()


async def test_a_help_answer_that_quotes_a_manual_is_not_called_a_false_fill(
    engine: Orchestrator, script: Script
) -> None:
    """Live: "vendor aur manufacturer mein kya fark hai" was replaced by "I filled no form"."""
    answer = "Vendor supplier hota hai; manufacturer company hai. Dono ka form bhar diya jata hai alag screen par."
    script.steps = [[("search_help", {"query": "vendor manufacturer fark"})], answer]

    reply = await engine.handle(identity(), Request("vendor aur manufacturer mein kya fark hai"))

    assert "koi form nahi bhara" not in reply.text


@pytest.mark.parametrize("message", ["vendor Sharma ko delete kar do", "delete the vendor Sharma", "Sharma vendor hata do"])
async def test_deleting_a_master_record_says_it_is_made_inactive_and_fills_nothing(
    engine: Orchestrator, script: Script, message: str
) -> None:
    """Live: "vendor Sharma ko delete kar do" filled a change form. The manual says vendors are made Inactive."""
    script.steps = ["should never be used"]

    reply = await engine.handle(identity(), Request(message))

    assert "Inactive" in reply.text
    assert not any(c.type == "patch_fields" for c in reply.commands)
    assert script.seen == []


async def test_removing_a_duplicate_is_still_left_to_the_model(engine: Orchestrator, script: Script) -> None:
    script.steps = ["Duplicate ke liye Vendor Master mein search kijiye."]

    reply = await engine.handle(identity(), Request("ek hi vendor do baar add ho gaya hai, duplicate hata do"))

    assert "Duplicate ke liye" in reply.text


async def test_the_next_task_of_a_list_is_done_when_the_user_says_next(engine: Orchestrator, script: Script, his: FakeHis) -> None:
    """v4.1 asked to save the old draft instead: the code keeps the list, so "next" needs no guess."""
    asked = "vendor Sharma Medicals dikhao phir vendor Gupta Pharma dikhao phir vendor Verma Agency dikhao"
    find = [("search_vendor", {"name": "Sharma Medicals"})]
    script.steps = [find, "Ye raha."]
    await engine.handle(identity(), Request(asked))
    for left, said in ((1, "haan, ab agla kaam karo"), (0, "next")):
        script.steps = [find, "Ye raha."]
        reply = await engine.handle(identity(), Request(said))
        assert ("Verma Agency" in reply.text) is bool(left)
    seen = " ".join(script.seen)
    assert "vendor Gupta Pharma dikhao" in seen and "agla kaam" not in seen


@pytest.mark.parametrize(("said", "is_it"), [
    ("next", True), ("ok next one", True), ("haan ab agla karo", True), ("हाँ अब अगला काम करो", True), ("agla step bhi kar do", True),
    ("agle hafte ki list dikhao", False), ("next week ka report", False), ("save karo", False), ("haan", False),
])
def test_what_counts_as_next(said: str, is_it: bool) -> None:
    assert small_talk.is_next(said) is is_it
