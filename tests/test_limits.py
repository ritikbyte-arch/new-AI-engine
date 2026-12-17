import tempfile
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest

from app.core.settings import Settings
from app.orchestration.orchestrator import Orchestrator, Request
from app.orchestration.state import MemoryStore
from app.persistence.audit import Audit
from tests.conftest import identity
from tests.fake_his import FakeHis
from tests.test_providers import admin_client, post


def test_a_user_can_ask_over_a_hundred_questions_a_day() -> None:
    assert Settings(_env_file=None).user_daily_tokens >= 100 * 7_000  # measured 7,085 a question


async def test_the_limit_message_says_it_is_this_softwares_limit() -> None:
    audit = Audit("sqlite+aiosqlite:///:memory:")
    await audit.start()
    engine = Orchestrator(Settings(_env_file=None, user_daily_tokens=0), MemoryStore(), audit, FakeHis().client())

    reply = await engine.handle(identity(), Request(message="vendor list dikhao please"))

    assert "HIS AI ki daily limit" in reply.text and reply.scope == "temporary_failure"
    await audit.engine.dispose()


@pytest.fixture
def folder() -> Iterator[Path]:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as name:
        yield Path(name)


def test_an_administrator_sets_the_limits_for_their_own_hospital(folder: Path) -> None:
    client, engine = admin_client(folder)

    reply = post(client, action="limits", userDailyTokens=50_000, tenantDailyTokens=400_000)

    assert reply.status_code == 200
    assert reply.json()["limits"] == {"user": 50_000, "tenant": 400_000, "usedToday": 0}
    assert engine.limits(1) == (50_000, 400_000)
    assert engine.limits(2) == (engine.settings.user_daily_tokens, engine.settings.tenant_daily_tokens)


@pytest.mark.parametrize(("user", "tenant"), [(0, 400_000), (500_000, 400_000), (50_000, 2_000_000_000)])
def test_a_senseless_limit_is_refused(folder: Path, user: int, tenant: int) -> None:
    client, engine = admin_client(folder)
    assert post(client, action="limits", userDailyTokens=user, tenantDailyTokens=tenant).status_code == 400
    assert engine.limits(1)[0] == engine.settings.user_daily_tokens


async def test_the_saved_limit_is_the_one_enforced(folder: Path) -> None:
    client, engine = admin_client(folder)
    post(client, action="limits", userDailyTokens=10_000, tenantDailyTokens=10_000)
    day = datetime.now(UTC).date().isoformat()
    await engine.store.add_usage(f"{day}:1", 10_000)

    reply = await engine.handle(identity(), Request(message="vendor list dikhao please"))

    assert "daily limit" in reply.text
