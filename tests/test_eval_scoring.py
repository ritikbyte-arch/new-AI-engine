"""The eval must score the model, not its own set-up (three faults found reading v4.1's failures, 2026-12-26)."""

from types import SimpleNamespace
from typing import Any

from app.providers.store import Chosen
from evals.run import check, use_model
from training.export import expectations


def _reply(text: str, components: tuple[str, ...] = (), commands: tuple[str, ...] = (), tools: tuple[str, ...] = ()) -> Any:
    return SimpleNamespace(text=text, scope="supported", components=[SimpleNamespace(type=c) for c in components],
                           commands=[SimpleNamespace(type=c) for c in commands], meta={"tools": list(tools)})


def test_a_report_shown_by_the_apps_own_code_counts() -> None:
    """"paracetamol ka stock kitna hai" is answered by lay_reports before any model: the table is there."""
    assert check({"tool": "run_report", "component": "table"}, [_reply("Details neeche hain.", ("table",))], []) == []
    assert check({"tool": "open_screen"}, [_reply("OPD Billing khol raha hoon.", (), ("navigate",))], []) == []


def test_saying_it_without_showing_it_still_fails() -> None:
    assert check({"tool": "run_report"}, [_reply("Details neeche hain.")], [])
    assert check({"tool": "search_vendor"}, [_reply("Details neeche hain.", ("table",))], [])
    assert check({"tool": "run_report"}, [_reply("x", ("table",), (), ("list_vendors",))], ["list_vendors"])


def test_the_tested_model_is_the_active_one() -> None:
    """--local left Claude active: approved patient lists were blocked and the tool filter was off."""
    engine: Any = SimpleNamespace(providers=SimpleNamespace(active=lambda _hosp: Chosen("anthropic", "x")))
    use_model(engine, Chosen("local", "his-llama"))
    assert engine.providers.active(1).provider == "local"


def test_each_wording_keeps_its_own_expectations() -> None:
    """The last wording of a scenario used to lend its language and fields to all the others."""
    seed = {"id": "s", "turns": ["x"], "hinglish": True, "tool": "a"}
    assert expectations({"style": "en", "expect": {"tool": "b"}}, seed) == {"tool": "b"}
    assert expectations({"style": "clear English"}, seed) == {"tool": "a"}
    assert expectations({"style": "very short, lowercase, hurried Hinglish"}, seed) == {"tool": "a", "hinglish": True}


def test_the_items_left_on_a_draft_are_checked() -> None:
    """A table alone is not enough: v4.1 showed one, with the earlier items gone (2026-12-28)."""
    reply = _reply("Badal diya.", ("table",))
    reply.components[0].rows = [["DOLO 650MG TAB", "30", "Strip"], ["ZINC 20MG TAB", "10", "Strip"]]
    assert check({"rows": ["dolo", "30 Strip", "Zinc"], "rows_absent": ["Amlodipine"]}, [reply], []) == []
    assert [kind for kind, _ in check({"rows": ["Amlodipine"], "rows_absent": ["Zinc"]}, [reply], [])] == ["rows", "rows"]
