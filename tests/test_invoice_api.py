"""The invoice route and its administrator switch: delegated token, size and type limits, off by default."""

import pytest
from httpx import ASGITransport, AsyncClient

from app.agents import invoice_reader as ir
from app.core.settings import Settings
from app.main import create_app
from app.main import identity as signed_in
from app.orchestration.orchestrator import Orchestrator
from tests.conftest import identity
from tests.test_invoice import PHARMA, PHOTO, RECEIVER, turn_on

JPEG = PHOTO


def client_for(engine: Orchestrator, caps: frozenset[str] = RECEIVER) -> AsyncClient:
    app = create_app(Settings(_env_file=None), orchestrator=engine)
    app.state.orchestrator = engine  # the lifespan is not run by this transport
    app.dependency_overrides[signed_in] = lambda: identity(caps)
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://test")


async def test_a_posted_photo_comes_back_as_a_chat_reply_with_screen_commands(engine: Orchestrator) -> None:
    async def reader(hosp: int, data: bytes, media: str) -> ir.Invoice:
        assert (hosp, media) == (1, "image/jpeg") and data.startswith(b"\xff\xd8")
        return PHARMA

    engine.invoice_reader = reader
    turn_on(engine)
    async with client_for(engine) as client:
        reply = await client.post("/v1/invoice", content=JPEG)
    body = reply.json()
    assert reply.status_code == 200 and reply.headers["cache-control"] == "no-store"
    assert [c["type"] for c in body["commands"]] == ["navigate", "patch_fields"]
    assert body["commands"][1]["formId"] == "stockReceivingForm"


@pytest.mark.parametrize("content", [b"MZ\x90\x00 not an image", b"<html>hi</html>", b""])
async def test_a_file_that_is_not_an_image_or_pdf_is_refused_before_any_model_call(
    engine: Orchestrator, content: bytes
) -> None:
    called: list[int] = []

    async def reader(hosp: int, data: bytes, media: str) -> ir.Invoice:
        called.append(1)
        return PHARMA

    engine.invoice_reader = reader
    turn_on(engine)
    async with client_for(engine) as client:
        body = (await client.post("/v1/invoice", content=content)).json()
    assert called == [] and body["commands"] == [] and "JPG" in body["text"]


async def test_a_file_over_the_limit_is_413(engine: Orchestrator) -> None:
    turn_on(engine)
    async with client_for(engine) as client:
        reply = await client.post("/v1/invoice", content=JPEG + b"0" * 8_000_000)
    assert reply.status_code == 413


async def test_only_an_administrator_can_switch_the_reader_and_it_needs_a_saved_key(engine: Orchestrator) -> None:
    async with client_for(engine, frozenset({"ai.admin"})) as client:
        refused = await client.post("/v1/admin/providers", json={"action": "invoice", "invoiceOn": True})
        assert refused.status_code == 400 and "API key" in refused.json()["detail"]
        engine.providers.save(1, "anthropic", "claude-haiku-5-5", "sk-ant-test-0000000000", "")
        done = await client.post(
            "/v1/admin/providers", json={"action": "invoice", "invoiceOn": True, "model": "claude-sonnet-5-6"}
        )
        assert done.json()["invoice"] == {"on": True, "model": "claude-sonnet-5-6", "source": "claude"}
        assert "sk-ant" not in done.text
    async with client_for(engine) as client:  # a receiver is not an administrator
        assert (await client.post("/v1/admin/providers", json={"action": "invoice", "invoiceOn": False})).status_code == 403
