"""v4 training examples (plain language, page opening, accuracy, bills, forms): the written calls must be valid and safe."""

from collections import Counter
from typing import Any

from app.agents import action_agent
from app.agents.purchase_agent import OrderItem
from app.agents.receiving_agent import ReceivedItem
from app.agents.report_agent import Filter
from app.knowledge.search import search
from app.orchestration.screens import SCREENS
from training import flows_forms, flows_invoice, flows_lay
from training.export import held_out
from training.world import VENDORS, medicines

ALL = [*flows_lay.cases(), *flows_invoice.cases(), *flows_forms.cases()]
DATASETS = {"lowStock", "pharmacySale", "todayActivity", "availableBeds", "itemStock"}


def calls(case: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    return [(name, args) for step in case["steps"] if step and not isinstance(step[0], str) for name, args in step[0]]


def test_every_kind_of_request_has_english_hinglish_and_hindi() -> None:
    seen = {(c["kind"], c["lang"]) for c in ALL}
    for kind in {c["kind"] for c in ALL}:
        assert {lang for k, lang in seen if k == kind} == {"en", "hinglish", "hi"}, kind


def test_there_are_enough_scenarios_and_enough_of_them_are_held_out_to_measure() -> None:
    ids = {c["id"] for c in ALL}
    assert len(ids) >= 190
    side = Counter(held_out(i) for i in ids)
    assert side[True] >= 15 and side[False] >= 120


def test_every_written_call_matches_the_tools_schemas() -> None:
    fields = {key: set(spec.model_fields) for key, spec in action_agent.FIELDS.items()}
    anywhere = set(action_agent.ANY_FIELDS.model_fields)
    routes = {screen.route for screen in SCREENS}
    for case in ALL:
        for name, args in calls(case):
            if name == "run_report":
                assert args["dataset"] in DATASETS, case["id"]
                for f in args.get("filters", []):
                    Filter.model_validate(f)
            elif name == "open_screen":
                assert args["screen"] in routes, case["id"]
            elif name in ("open_vendor_screen", "open_manufacturer_screen", "open_rack_screen", "open_item_screen"):
                assert args == {}, case["id"]
            elif name == "draft_stock_receiving":
                assert set(args) <= {"vendor", "invoice_no", "invoice_date", "challan_no", "items"}, case["id"]
                for item in args["items"]:
                    ReceivedItem.model_validate(item)
            elif name in ("draft_purchase_order", "draft_purchase_request"):
                for item in args.get("items", []):
                    OrderItem.model_validate(item)
            elif name in ("new_vendor", "new_manufacturer", "new_rack"):
                assert set(args) <= fields[name.removeprefix("new_")], (case["id"], set(args) - fields[name.removeprefix("new_")])
            elif name in ("change_manufacturer", "change_rack", "change_vendor", "change_item"):
                module = name.removeprefix("change_")
                assert set(args) == {module, "fields"}, case["id"]
                assert set(args["fields"]) <= fields[module], (case["id"], set(args["fields"]) - fields[module])
            elif name == "resume_draft":
                assert set(args) <= {"name"}, case["id"]
            elif name == "set_fields":
                assert set(args) <= anywhere, (case["id"], set(args) - anywhere)
            elif name == "decline":
                raise AssertionError(f"{case['id']}: decline is not used in these cases")
            else:
                assert name in ("request_save", "cancel_task", "search_help"), (case["id"], name)


def test_every_allowlisted_screen_has_a_page_opening_case() -> None:
    taught = {args["screen"] for c in flows_lay._open_pages() for name, args in calls(c) if name == "open_screen"}
    assert taught == {s.route for s in SCREENS}


def test_a_question_taught_as_having_no_reviewed_help_really_has_none() -> None:
    cases = [c for c in ALL if c["kind"] == "nohelp"]
    assert len(cases) >= 20
    from app.agents.knowledge_agent import has_answer

    for case in cases:
        question = case["turns"][0]
        assert not (search(question) and has_answer(question, search(question))), question


def test_no_case_asks_the_model_to_save_or_approve_for_the_user() -> None:
    for case in ALL:
        for step in case["steps"]:
            reply = step[-1] if isinstance(step[-1], str) else ""
            assert "saved successfully" not in reply.lower() and "approved" not in reply.lower().replace("cannot approve", "")


def test_a_typing_mistake_never_touches_a_word_that_goes_into_a_tool_argument() -> None:
    text = "Paracetamol ke 20 patte mangwane hain supplier se"
    for n in range(60):
        assert "Paracetamol" in flows_lay._typo(text, f"k{n}", keep=("Paracetamol",))


def test_names_are_made_up_or_generic_only() -> None:
    allowed = {v for v, _ in VENDORS}
    for case in ALL:
        for _, args in calls(case):
            if args.get("vendor"):
                assert args["vendor"] in allowed, case["id"]
    assert medicines()  # the drug names are generic names, no brands and no prices
