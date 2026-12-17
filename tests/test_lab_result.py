"""Lab result entry: values are read by code, never by a model, and only put into the test open on screen."""

import json

import pytest

from app.orchestration import lab_result
from app.orchestration.orchestrator import Orchestrator, Request
from tests.conftest import Script, identity

TECH = frozenset({"labResult.create"})
ON_TEST = "sample-result-entry/pathology/gws%2f00000426/7/12/345"


@pytest.mark.parametrize(
    ("message", "pairs"),
    [
        ("Hemoglobin 13.2, TLC 7,000 aur platelet count 2.5", [["Hemoglobin", "13.2"], ["TLC", "7000"], ["platelet count", "2.5"]]),
        ("HbA1c: 5.6 %\nVitamin B12 = 300", [["HbA1c", "5.6"], ["Vitamin B12", "300"]]),
        ("T3 1.2; HBsAg negative", [["T3", "1.2"], ["HBsAg", "Negative"]]),
        ("Hb is 11 karo", [["Hb", "11"]]),
    ],
)
def test_dictated_values_are_read(message: str, pairs: list[list[str]]) -> None:
    assert lab_result.read(message) == pairs


@pytest.mark.parametrize(
    "message",
    ["save kaise kare", "Hb 13 ka matlab kya hai", "hello", "Hb 13, aur patient theek hai", "13.2", "approve kar do"],
)
def test_anything_else_is_left_alone(message: str) -> None:
    assert lab_result.read(message) is None


async def test_values_go_to_the_open_test_and_to_no_model(engine: Orchestrator, script: Script) -> None:
    reply = await engine.handle(identity(TECH), Request("Hemoglobin 13.2, TLC 7000", route=ON_TEST))

    patch = next(c for c in reply.commands if c.type == "patch_fields")
    assert (patch.form_id, patch.values["test"]) == ("labResultForm", "345")
    assert json.loads(patch.values["results"]) == [["Hemoglobin", "13.2"], ["TLC", "7000"]]
    assert script.seen == [] and reply.meta["private"] is True and "13.2" not in reply.text
    kept = (await engine.store.load(identity(TECH).scope_key)).model_dump_json()
    assert "13.2" not in kept and "Hemoglobin" not in kept
    assert not any(c.type == "navigate" for c in reply.commands)


async def test_no_right_no_fill(engine: Orchestrator, script: Script) -> None:
    reply = await engine.handle(identity(), Request("Hemoglobin 13.2", route=ON_TEST))

    assert reply.commands == [] and script.seen == []


async def test_the_model_never_sees_the_patient_in_the_screen_address(engine: Orchestrator, script: Script) -> None:
    script.steps = ["Save button neeche hai."]

    await engine.handle(identity(TECH), Request("save kaise kare", route=ON_TEST))

    assert "00000426" not in " ".join(script.seen) and "sample-result-entry" in " ".join(script.seen)
