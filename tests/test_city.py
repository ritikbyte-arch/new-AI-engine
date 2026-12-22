"""City on a master form: exact name fills, several are asked, a missing one is said, the full list clicks in."""

from typing import Any

import pytest

from app.orchestration.orchestrator import Orchestrator, Request
from app.responses import schemas as s
from tests.conftest import Script, identity
from tests.fake_his import PLACES
from tests.test_flow import of

OFFICES = [{"id": 900 + n, "name": f"Area{n} SO Varanasi"} for n in range(10)] + [{"id": 950, "name": "Sigra"}]


@pytest.fixture(autouse=True)
def offices(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(PLACES["cities"], 91, OFFICES)


async def add(engine: Orchestrator, script: Script, city: str) -> Any:
    fields = {"vendorName": "Zed Health", "state": "Uttar Pradesh", "district": "Varanasi", "city": city}
    script.steps = [[("new_vendor", {"fields": fields})], "Ok."]
    return await engine.handle(identity(), Request(message=f"naya vendor Zed Health add karo, city {city}"))


def patched(reply: Any) -> dict[str, str]:
    return dict(next(c for c in reply.commands if c.type == "patch_fields").values)


async def test_an_exact_city_is_filled(engine: Orchestrator, script: Script) -> None:
    assert patched(await add(engine, script, "sigra"))["cityId"] == "950"


async def test_two_cities_with_one_name_are_asked(
    engine: Orchestrator, script: Script, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(PLACES["cities"], 91, [{"id": 1, "name": "Ramnagar"}, {"id": 2, "name": "Ramnagar"}])
    reply = await add(engine, script, "Ramnagar")
    assert "cityId" not in patched(reply) and len(of(reply, s.PickList).options) == 2


async def test_without_an_exact_city_every_near_one_is_offered(engine: Orchestrator, script: Script) -> None:
    reply = await add(engine, script, "Varanasi")
    assert "No city is named exactly 'Varanasi'" in reply.text
    assert len(of(reply, s.PickList).options) == 10


async def test_a_city_that_does_not_exist_is_said(engine: Orchestrator, script: Script) -> None:
    reply = await add(engine, script, "Atlantis")
    assert "does not exist" in reply.text and "saari city dikhao" in reply.text
    assert "cityId" not in patched(reply)


@pytest.mark.parametrize("asked", ["saari city dikhao", "show all city present here", "city list", "सभी शहर दिखाओ"])
async def test_every_city_is_listed_and_a_click_fills_it(
    engine: Orchestrator, script: Script, asked: str
) -> None:
    await add(engine, script, "Atlantis")
    reply = await engine.handle(identity(), Request(message=asked))
    options = of(reply, s.PickList).options
    assert len(options) == 11 and reply.meta["tools"] == []  # code answers, not the model
    wanted = next(i for i, o in enumerate(options) if o.label == "Sigra")
    reply = await engine.handle(identity(), Request(action="pick_place", value=options[wanted].value))
    assert patched(reply)["cityId"] == "950"


async def test_typing_a_listed_name_fills_it(engine: Orchestrator, script: Script) -> None:
    await add(engine, script, "Varanasi")
    reply = await engine.handle(identity(), Request(message="Area3 SO Varanasi"))
    assert patched(reply)["cityId"] == "903"


async def test_changing_only_the_city_asks_between_two_of_one_name(
    engine: Orchestrator, script: Script, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(PLACES["cities"], 91, [{"id": 1, "name": "Marui"}, {"id": 2, "name": "Marui"}])
    await add(engine, script, "Atlantis")  # the district is now on the form
    script.steps = [[("set_fields", {"fields": {"city": "Marui"}})], "Ok."]
    reply = await engine.handle(identity(), Request(message="city Marui kar do"))
    assert "does not exist" not in reply.text
    assert len(of(reply, s.PickList).options) == 2


@pytest.mark.parametrize("main", ["Varanasi City", "Varanasi City SO"])
async def test_the_city_of_that_name_is_filled_and_named(
    engine: Orchestrator, script: Script, monkeypatch: pytest.MonkeyPatch, main: str
) -> None:
    rows = [{"id": 1, "name": "Lanka (Varanasi)"}, {"id": 2, "name": main}, {"id": 3, "name": "Varanasi G.P.O."}]
    monkeypatch.setitem(PLACES["cities"], 91, rows)
    reply = await add(engine, script, "Varanasi")
    assert patched(reply)["cityId"] == "2"
    assert main in reply.text  # the user is told which entry went in
