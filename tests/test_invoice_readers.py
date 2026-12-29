"""A model is saved once and ticked for the chat, for invoices, or both: Claude, GPT, Gemini or one in the hospital."""

import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from pydantic_ai.models import Model

from app import main
from app.agents import invoice_reader as ir
from app.agents import invoice_vision
from app.orchestration import invoice_turn
from app.orchestration.orchestrator import Orchestrator
from app.providers.store import BadProvider, ProviderStore
from tests.test_invoice import PHARMA
from tests.test_invoice_api import client_for

KEY = "test-key-0000000000"
LOCAL_URL = "http://127.0.0.1:11434/v1"
PHOTO = b"\xff\xd8\xff test"


@pytest.fixture
def store() -> Iterator[ProviderStore]:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as name:
        yield ProviderStore(Path(name) / "providers.json", Path(name) / "store.key")


@pytest.mark.parametrize(("source", "provider"), [("claude", "anthropic"), ("openai", "openai"), ("gemini", "gemini")])
def test_a_cloud_reader_needs_its_saved_key_and_uses_the_saved_model(
    store: ProviderStore, source: str, provider: str
) -> None:
    with pytest.raises(BadProvider, match="API key"):
        store.set_invoice(1, True, "", source)
    store.save(1, provider, "the-saved-model", KEY, "")
    store.set_invoice(1, True, "", source)
    assert store.invoice(1) == (True, "the-saved-model") and store.invoice_source(1) == source
    store.save(1, provider, "a-newer-model", "", "")  # configured once: invoices follow the change
    assert store.invoice(1) == (True, "a-newer-model")


def test_the_local_model_can_be_ticked_to_read_the_pictures_itself(store: ProviderStore) -> None:
    with pytest.raises(BadProvider, match="local model"):
        store.set_invoice(1, True, "", "local_model")
    store.save(1, "local", "qwen-vl", "", LOCAL_URL)  # a server without a key is allowed
    store.set_invoice(1, True, "", "local_model")
    assert store.invoice(1) == (True, "qwen-vl") and store.invoice_source(1) == "local_model"


@pytest.mark.parametrize(
    ("source", "provider", "url"),
    [("openai", "openai", ""), ("local_model", "local", LOCAL_URL), ("vision", "vision", LOCAL_URL)],
)
def test_removing_the_model_that_reads_invoices_turns_reading_off(
    store: ProviderStore, source: str, provider: str, url: str
) -> None:
    store.save(1, provider, "m", KEY, url)
    store.set_invoice(1, True, "", source)
    store.remove(1, "groq")
    assert store.invoice(1)[0] is True
    store.remove(1, provider)
    assert store.invoice(1)[0] is False


@pytest.mark.parametrize("source", ["openai", "gemini"])
async def test_the_picture_goes_to_the_ticked_cloud_model(
    engine: Orchestrator, monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    engine.providers.save(1, "anthropic", "claude-haiku-5-5", KEY, "")
    engine.providers.save(1, source, "picture-model", KEY, "")
    engine.providers.set_invoice(1, True, "", source)
    asked: list[Model] = []

    async def read(model: Model, data: bytes, media: str) -> ir.Invoice:
        asked.append(model)
        return PHARMA

    monkeypatch.setattr(ir, "read_invoice", read)
    await invoice_turn.read_with_saved_key(engine, 1, PHOTO, "image/jpeg")
    assert [(m.system, m.model_name) for m in asked] == [("openai" if source == "openai" else "google", "picture-model")]


async def test_the_local_model_is_asked_on_the_hospital_server(
    engine: Orchestrator, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine.providers.save(1, "local", "qwen-vl", "", LOCAL_URL)
    engine.providers.set_invoice(1, True, "", "local_model")
    asked: list[tuple[Any, ...]] = []

    async def read(*args: Any) -> ir.Invoice:
        asked.append(args[1:4])
        return PHARMA

    monkeypatch.setattr(invoice_vision, "read_picture", read)
    await invoice_turn.read_with_saved_key(engine, 1, PHOTO, "image/jpeg")
    assert asked == [(LOCAL_URL, "", "qwen-vl")]


async def test_the_admin_screen_can_tick_a_reader(engine: Orchestrator) -> None:
    async with client_for(engine, frozenset({"ai.admin"})) as client:
        engine.providers.save(1, "gemini", "gemini-3.5-flash-lite", KEY, "")
        body = {"action": "invoice", "invoiceOn": True, "invoiceSource": "gemini"}
        done = await client.post("/v1/admin/providers", json=body)
        assert done.json()["invoice"] == {"on": True, "model": "gemini-3.5-flash-lite", "source": "gemini"}
        assert KEY not in done.text


@pytest.mark.parametrize(("source", "provider"), [("vision", "vision"), ("local_model", "local")])
def test_a_model_inside_the_hospital_is_asked_by_its_own_name(store: ProviderStore, source: str, provider: str) -> None:
    """The older screen stored the Claude model name beside any reader: it must not be sent to a hospital server."""
    store.save(1, provider, "patram", KEY, LOCAL_URL)
    store.set_invoice(1, True, "claude-haiku-5-5", source)
    assert store.invoice(1) == (True, "patram")


# ---------------------------------------------------------------- a different model or key only for invoices

INVOICE_KEY = "invoice-key-99999999"


def test_invoices_can_have_their_own_model_and_key(store: ProviderStore) -> None:
    store.save(1, "anthropic", "claude-sonnet-5-5", KEY, "")
    store.set_invoice(1, True, "claude-haiku-5-5", "claude", INVOICE_KEY, separate=True)
    assert store.invoice(1) == (True, "claude-haiku-5-5")
    assert store.invoice_key(1) == INVOICE_KEY
    chat = store.get(1, "anthropic")
    assert chat is not None and (chat.model, chat.key) == ("claude-sonnet-5-5", KEY)  # the chat is untouched
    assert INVOICE_KEY not in store.path.read_text(encoding="utf-8")


def test_an_empty_key_keeps_the_invoice_key_and_switching_off_the_option_forgets_it(store: ProviderStore) -> None:
    store.save(1, "anthropic", "claude-sonnet-5-5", KEY, "")
    store.set_invoice(1, True, "claude-haiku-5-5", "claude", INVOICE_KEY, separate=True)
    store.set_invoice(1, True, "claude-opus-5-5", "claude", "", separate=True)
    assert store.invoice_key(1) == INVOICE_KEY
    store.set_invoice(1, True, "", "claude")
    assert store.invoice_key(1) == "" and store.invoice(1) == (True, "claude-sonnet-5-5")


def test_an_invoice_key_is_never_given_to_another_company(store: ProviderStore) -> None:
    store.save(1, "anthropic", "claude-sonnet-5-5", KEY, "")
    store.save(1, "gemini", "gemini-3.5-flash-lite", KEY, "")
    store.set_invoice(1, True, "", "claude", INVOICE_KEY, separate=True)
    store.set_invoice(1, True, "", "gemini", "", separate=True)
    assert store.invoice_key(1) == ""


@pytest.mark.parametrize("source", ["vision", "local_model"])
def test_a_hospital_model_takes_no_separate_key(store: ProviderStore, source: str) -> None:
    store.save(1, "vision" if source == "vision" else "local", "patram", KEY, LOCAL_URL)
    with pytest.raises(BadProvider, match="cloud"):
        store.set_invoice(1, True, "x", source, INVOICE_KEY, separate=True)


async def test_the_picture_is_read_with_the_invoice_key_and_model(
    engine: Orchestrator, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine.providers.save(1, "gemini", "chat-model", KEY, "")
    engine.providers.set_invoice(1, True, "picture-model", "gemini", INVOICE_KEY, separate=True)
    built: list[Any] = []
    monkeypatch.setattr(invoice_turn, "build_model", lambda settings, hosp, chosen: built.append(chosen))

    async def read(model: Model, data: bytes, media: str) -> ir.Invoice:
        return PHARMA

    monkeypatch.setattr(ir, "read_invoice", read)
    await invoice_turn.read_with_saved_key(engine, 1, PHOTO, "image/jpeg")
    assert [(c.model, c.key) for c in built] == [("picture-model", INVOICE_KEY)]


async def test_the_admin_screen_saves_and_tests_the_invoice_settings_without_seeing_the_key(
    engine: Orchestrator, monkeypatch: pytest.MonkeyPatch
) -> None:
    tried: list[tuple[str, str]] = []

    async def ping(settings: Any, hosp: int, chosen: Any) -> dict[str, object]:
        tried.append((chosen.model, chosen.key))
        return {"ok": True, "message": "Connected.", "ms": 1}

    monkeypatch.setattr(main, "test_provider", ping)
    async with client_for(engine, frozenset({"ai.admin"})) as client:
        engine.providers.save(1, "anthropic", "claude-sonnet-5-5", KEY, "")
        body = {"action": "invoice", "invoiceOn": True, "invoiceSource": "claude", "model": "claude-haiku-5-5",
                "invoiceSeparate": True, "apiKey": INVOICE_KEY}
        done = await client.post("/v1/admin/providers", json=body)
        assert done.json()["invoice"] == {"on": True, "model": "claude-haiku-5-5", "source": "claude",
                                          "separate": True, "keyHint": INVOICE_KEY[-4:]}
        assert INVOICE_KEY not in done.text
        tested = await client.post("/v1/admin/providers", json={"action": "testInvoice"})
        assert tested.json()["test"]["ok"] is True and tried == [("claude-haiku-5-5", INVOICE_KEY)]
        assert INVOICE_KEY not in tested.text
