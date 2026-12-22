"""The model's own open_screen tool: one call opens any allowlisted screen, and nothing else."""

import typing

from app.orchestration import screens
from app.orchestration.orchestrator import Orchestrator, Request
from app.orchestration.state import State
from app.orchestration.tool_scope import needed, wanted
from tests.conftest import Script, identity


def test_the_tool_schema_lists_exactly_the_allowlisted_screens() -> None:
    allowed = set(typing.get_args(screens.ScreenName))
    assert allowed == {s.route for s in screens.SCREENS}


async def test_the_model_opens_a_screen_by_calling_the_tool(engine: Orchestrator, script: Script) -> None:
    # a sentence the code path does not recognise, so the model has to decide
    script.steps = [[("open_screen", {"screen": "stock-receiving"})], "Stock Receiving khul gayi hai."]

    reply = await engine.handle(identity(), Request("mujhe wahan le chalo jahan maal ki entry hoti hai"))

    assert [(c.type, c.route) for c in reply.commands] == [("navigate", "stock-receiving")]


async def test_a_route_outside_the_allowlist_is_refused(engine: Orchestrator, script: Script) -> None:
    script.steps = [[("open_screen", {"screen": "admin/users"})], "Nahi khul sakta."]

    reply = await engine.handle(identity(), Request("mujhe wahan le chalo jahan maal ki entry hoti hai"))

    assert not any(c.type == "navigate" for c in reply.commands)


def test_the_tool_is_offered_whatever_the_topic() -> None:
    topics = needed("mujhe wahan le chalo", "dashboard", State()) or set()
    assert wanted("open_screen", topics)
