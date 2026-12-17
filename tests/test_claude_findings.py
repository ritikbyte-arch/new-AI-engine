from types import SimpleNamespace
from typing import Any, cast

from app.agents import guard, report_agent


async def test_a_missing_permission_is_recorded_as_no_permission() -> None:
    turn = SimpleNamespace(scope="supported", fixed_text="", show=lambda _: None)

    await guard.decline(cast(Any, SimpleNamespace(deps=turn)), "no_permission", "hinglish")

    assert turn.scope == "no_permission" and "permission" in turn.fixed_text


def test_the_model_is_told_every_listed_report_is_permitted() -> None:
    lines = report_agent.catalog_lines([])
    assert "each one listed here is permitted" in lines
