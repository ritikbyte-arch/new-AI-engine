import tempfile
from collections.abc import AsyncIterator, Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from app.core.security import Identity
from app.core.settings import Settings
from app.orchestration.orchestrator import Orchestrator
from app.orchestration.state import MemoryStore
from app.persistence.audit import Audit
from tests.fake_his import FakeHis

ALL_CAPS = frozenset({"vendor.read", "vendor.create", "vendor.update"})


def identity(caps: frozenset[str] = ALL_CAPS, branch: int = 1, conversation: str = "c1") -> Identity:
    return Identity("token", 7, 1, branch, 3, "p1", caps, conversation)


@pytest.fixture(autouse=True)
def no_saved_provider(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Tests must never read the real AI Admin settings: that would call a paid model with a saved key."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        monkeypatch.setenv("HISAI_PROVIDER_STORE_FILE", str(Path(folder) / "providers.json"))
        monkeypatch.setenv("HISAI_PROVIDER_STORE_KEY_FILE", str(Path(folder) / "store.key"))
        yield


class Script:
    """Scripted model: each step is a list of (tool, args) or the final text. Records what it was sent."""

    def __init__(self) -> None:
        self.steps: list[Any] = []
        self.seen: list[str] = []

    def respond(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        self.seen.append(str(messages))
        step = self.steps.pop(0)
        if isinstance(step, str):
            return ModelResponse(parts=[TextPart(step)])
        return ModelResponse(parts=[ToolCallPart(name, args) for name, args in step])


@pytest.fixture
def his() -> FakeHis:
    return FakeHis()


@pytest.fixture
def script() -> Script:
    return Script()


@pytest.fixture
async def engine(his: FakeHis, script: Script) -> AsyncIterator[Orchestrator]:
    audit = Audit("sqlite+aiosqlite:///:memory:")
    await audit.start()
    http = his.client()
    factory: Callable[[int], FunctionModel] = lambda _hosp: FunctionModel(script.respond)
    yield Orchestrator(Settings(_env_file=None), MemoryStore(), audit, http, factory)
    await http.aclose()
    await audit.engine.dispose()
