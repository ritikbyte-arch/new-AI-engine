from typing import Any

import pytest

from app.orchestration.orchestrator import Orchestrator, Request
from app.providers.store import Chosen
from tests.conftest import ALL_CAPS, Script, identity
from tests.fake_his import FakeHis

WARD = identity(ALL_CAPS | {"admittedPatient.read"})
ROWS: dict[str, Any] = {
    "title": "Admitted patients",
    "columns": ["Patient", "UHID", "Department"],
    "rows": [["Zed Testperson", "T-4471", "Medicine"]],
    "total": 1,
    "lines": 1,
    "patient": True,
}


def approve(his: FakeHis, engine: Orchestrator, monkeypatch: pytest.MonkeyPatch, active: str) -> None:
    his.datasets_extra = [
        {"key": "admittedPatient", "title": "Admitted patients", "dated": False, "patient": True,
         "approvedProvider": "anthropic", "fields": []}
    ]
    his.reports = [ROWS]
    monkeypatch.setattr(engine.providers, "active", lambda hosp: Chosen(active, "m") if active else None)


async def test_the_model_never_sees_a_patient_row(
    engine: Orchestrator, script: Script, his: FakeHis, monkeypatch: pytest.MonkeyPatch
) -> None:
    approve(his, engine, monkeypatch, "anthropic")
    script.steps = [[("run_report", {"dataset": "admittedPatient"})], "1 patient admit hai, list neeche hai."]

    reply = await engine.handle(WARD, Request("kaun kaun admit hai"))

    table = reply.components[0]
    assert table.type == "table" and table.rows[0][0] == "Zed Testperson"  # the screen gets the list
    assert "Zed Testperson" not in " ".join(script.seen) and "T-4471" not in " ".join(script.seen)


@pytest.mark.parametrize("active", ["openai", ""])
async def test_patient_reports_need_the_approved_model(
    engine: Orchestrator, script: Script, his: FakeHis, monkeypatch: pytest.MonkeyPatch, active: str
) -> None:
    approve(his, engine, monkeypatch, active)
    script.steps = [[("run_report", {"dataset": "admittedPatient"})], "Ye report abhi band hai."]

    reply = await engine.handle(WARD, Request("kaun kaun admit hai"))

    assert his.report_queries == [] and not reply.components


async def test_without_the_right_the_model_is_told_approval_may_be_the_reason(
    engine: Orchestrator, script: Script
) -> None:
    script.steps = ["Patient reports abhi on nahi hain."]

    await engine.handle(identity(), Request("kaun kaun admit hai"))

    assert "hospital's approval" in script.seen[0]
    lacks = script.seen[0].split("User lacks:")[1].split("Admitted")[0]
    assert "admittedPatient" not in lacks


async def test_the_opd_list_is_gated_and_hidden_from_the_model_too(
    engine: Orchestrator, script: Script, his: FakeHis, monkeypatch: pytest.MonkeyPatch
) -> None:
    approve(his, engine, monkeypatch, "openai")
    his.datasets_extra[0]["key"] = "opdPatient"
    script.steps = [[("run_report", {"dataset": "opdPatient"})], "Ye report abhi band hai."]

    await engine.handle(identity(ALL_CAPS | {"opdPatient.read"}), Request("aaj ke OPD patient"))

    assert his.report_queries == []
    assert "opdPatient" not in script.seen[0].split("User lacks:")[1].split("patient lists")[0]


@pytest.mark.parametrize("active", ["local", ""])
async def test_the_model_is_told_to_name_approval_as_the_reason(
    engine: Orchestrator, script: Script, his: FakeHis, monkeypatch: pytest.MonkeyPatch, active: str
) -> None:
    """Not 'no permission' and not 'not in the software': the report exists and only the approval is missing."""
    approve(his, engine, monkeypatch, active)
    script.steps = ["Patient reports abhi band hain."]

    await engine.handle(WARD, Request("kaun kaun admit hai"))

    asked = script.seen[0]
    assert "admittedPatient" in asked.split("Patient reports are off")[1]
    assert "not a permission problem" in asked and "not a missing feature" in asked
