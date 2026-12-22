import dataclasses
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic_ai.exceptions import ModelAPIError, ModelHTTPError
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from app.core.settings import Settings
from app.main import create_app
from app.main import identity as signed_in
from app.orchestration.orchestrator import Orchestrator
from app.orchestration.state import MemoryStore
from app.persistence.audit import Audit
from app.providers import check
from app.providers.models import build_model, model_settings, seconds_to_answer
from app.providers.store import ProviderStore
from tests.conftest import identity
from tests.fake_his import FakeHis

KEY = "test-key-not-real-1234"  # synthetic


@pytest.fixture
def folder() -> Iterator[Path]:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as name:
        yield Path(name)


def store_in(folder: Path) -> ProviderStore:
    return ProviderStore(folder / "providers.json", folder / "store.key")


def admin_client(folder: Path, hosp_id: int = 1) -> tuple[TestClient, Orchestrator]:
    settings = Settings(_env_file=None, provider_order=[])
    audit = Audit("sqlite+aiosqlite:///:memory:")
    engine = Orchestrator(
        settings, MemoryStore(), audit, FakeHis().client(), providers=store_in(folder)
    )
    app = create_app(settings, engine)
    who = dataclasses.replace(identity(), hosp_id=hosp_id, capabilities=frozenset({"ai.admin"}))
    app.dependency_overrides[signed_in] = lambda: who
    client = TestClient(app)
    client.__enter__()
    client.portal.call(audit.start)  # type: ignore[union-attr]
    return client, engine


def post(client: TestClient, **body: Any) -> Any:
    return client.post("/v1/admin/providers", json=body)


def test_a_saved_key_is_encrypted_on_disk_and_never_sent_back(folder: Path) -> None:
    client, _ = admin_client(folder)
    assert post(client, action="save", provider="anthropic", model="claude-sonnet-5-5", apiKey=KEY).status_code == 200

    listed = post(client, action="list")

    assert KEY not in listed.text and KEY not in (folder / "providers.json").read_text()
    row = next(p for p in listed.json()["providers"] if p["provider"] == "anthropic")
    assert (row["hasKey"], row["keyHint"], row["active"]) == (True, "1234", False)
    assert store_in(folder).get(1, "anthropic").key == KEY  # type: ignore[union-attr]


def test_saving_without_a_key_keeps_the_saved_one(folder: Path) -> None:
    client, engine = admin_client(folder)
    post(client, action="save", provider="groq", model="a", apiKey=KEY)
    post(client, action="save", provider="groq", model="b")
    saved = engine.providers.get(1, "groq")
    assert saved and (saved.model, saved.key) == ("b", KEY)


def test_the_chosen_provider_is_the_only_one_used_and_only_for_its_hospital(folder: Path) -> None:
    client, engine = admin_client(folder)
    post(client, action="save", provider="anthropic", model="claude-sonnet-5-5", apiKey=KEY)
    assert post(client, action="use", provider="anthropic").status_code == 200

    model = build_model(engine.settings, 1, chosen=engine.providers.active(1))

    assert model.model_name == "claude-sonnet-5-5"
    assert engine.providers.active(2) is None
    post(client, action="use", provider="")
    assert engine.providers.active(1) is None


def test_a_provider_without_a_key_cannot_be_chosen(folder: Path) -> None:
    client, _ = admin_client(folder)
    assert post(client, action="use", provider="openai").status_code == 400
    assert post(client, action="save", provider="openai", model="gpt-5-mini").status_code == 400


@pytest.mark.parametrize(
    ("url", "status"),
    [
        ("http://localhost:11434/v1", 200),
        ("http://127.0.0.1:8000/v1", 200),
        ("http://192.168.1.20:8000/v1", 200),
        ("http://169.254.169.254/latest", 400),
        ("http://8.8.8.8/v1", 400),
        ("http://example.com/v1", 400),
        ("file:///etc/passwd", 400),
        ("http://user:pw@127.0.0.1/v1", 400),
    ],
)
def test_a_local_model_must_be_on_this_network(folder: Path, url: str, status: int) -> None:
    client, _ = admin_client(folder)
    assert post(client, action="save", provider="local", model="m", baseUrl=url).status_code == status


def test_only_an_administrator_may_manage_providers(folder: Path) -> None:
    client, _ = admin_client(folder)
    client.app.dependency_overrides[signed_in] = lambda: identity()  # type: ignore[attr-defined]
    assert post(client, action="list").status_code == 403


def test_a_bad_request_does_not_echo_the_key(folder: Path) -> None:
    client, _ = admin_client(folder)
    reply = post(client, action="save", provider="nope", model="m", apiKey=KEY)
    assert reply.status_code == 422 and KEY not in reply.text


def test_testing_a_provider_checks_that_it_can_call_tools(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart("ping", {})])
        return ModelResponse(parts=[TextPart("OK")])

    client, _ = admin_client(folder)
    post(client, action="save", provider="anthropic", model="m", apiKey=KEY)
    monkeypatch.setattr(check, "build_model", lambda *a, **k: FunctionModel(respond))

    result = post(client, action="test", provider="anthropic").json()["test"]

    assert (result["ok"], result["message"]) == (True, "Connected. The model answered and can use tools.")


@pytest.mark.parametrize(("status", "words"), [(401, "key was rejected"), (404, "model name"), (429, "limit")])
def test_a_failed_test_explains_without_repeating_the_provider_text(
    folder: Path, monkeypatch: pytest.MonkeyPatch, status: int, words: str
) -> None:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise ModelHTTPError(status, "m", f"bad key {KEY}")

    client, _ = admin_client(folder)
    post(client, action="save", provider="anthropic", model="m", apiKey=KEY)
    monkeypatch.setattr(check, "build_model", lambda *a, **k: FunctionModel(respond))

    reply = post(client, action="test", provider="anthropic")

    assert reply.json()["test"]["ok"] is False and words in reply.json()["test"]["message"]
    assert KEY not in reply.text


def test_chat_runs_on_the_chosen_model(folder: Path) -> None:
    client, engine = admin_client(folder)
    post(client, action="save", provider="anthropic", model="claude-sonnet-5-5", apiKey=KEY)
    post(client, action="use", provider="anthropic")
    assert engine.model_factory(1).model_name == "claude-sonnet-5-5"


def test_an_unreachable_server_says_so_plainly(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise ModelAPIError("m", "Connection error.")

    client, _ = admin_client(folder)
    post(client, action="save", provider="local", model="m", baseUrl="http://localhost:1/v1")
    monkeypatch.setattr(check, "build_model", lambda *a, **k: FunctionModel(respond))

    assert "Check the address" in post(client, action="test", provider="local").json()["test"]["message"]


def test_only_a_local_model_gets_longer_to_answer() -> None:
    from app.providers.models import model_settings
    from app.providers.store import Chosen

    settings = Settings(_env_file=None)
    assert model_settings(settings)["timeout"] == 30
    assert model_settings(settings, Chosen("anthropic", "claude"))["timeout"] == 30
    assert model_settings(settings, Chosen("local", "qwen3:4b"))["timeout"] == 240
    assert model_settings(settings)["max_tokens"] == 1500
    assert model_settings(settings, Chosen("local", "qwen3:4b"))["max_tokens"] == 4000, "a thinking model needs room"


def test_nvidia_is_a_cloud_provider_at_its_fixed_address(folder: Path) -> None:
    client, engine = admin_client(folder)
    assert post(client, action="save", provider="nvidia", model="qwen/qwen4-35b-a3b").status_code != 200, "needs a key"
    post(client, action="save", provider="nvidia", model="qwen/qwen4-35b-a3b", apiKey=KEY,
         baseUrl="http://192.168.1.9/v1")
    post(client, action="use", provider="nvidia")
    chosen = engine.providers.active(1)

    model = build_model(engine.settings, 1, chosen=chosen)

    assert str(model.base_url).rstrip("/") == "https://integrate.api.nvidia.com/v1", "a typed address is ignored"
    assert model_settings(engine.settings, chosen)["max_tokens"] == 4000, "its models think before answering"
    assert seconds_to_answer(engine.settings, chosen) == engine.settings.local_timeout_seconds
