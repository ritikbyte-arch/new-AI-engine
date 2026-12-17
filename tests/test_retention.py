import tempfile
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from sqlalchemy import select

from app.persistence.audit import Audit, AuditRow


@pytest.fixture
def folder() -> Iterator[Path]:
    # not tmp_path: its shared root is not writable on every Windows machine
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as name:
        yield Path(name)


async def test_audit_rows_older_than_the_retention_period_are_deleted(folder: Path) -> None:
    audit = Audit(f"sqlite+aiosqlite:///{(folder / 'a.db').as_posix()}", keep_days=90)
    await audit.start()
    now = datetime.now(UTC)
    for age in (91, 89):
        await audit.write(
            at=now - timedelta(days=age), correlation_id=str(age), hosp_id=1, user_id=1, event="turn"
        )
    await audit.start()  # a restart purges
    async with audit.session() as session:
        kept = list((await session.execute(select(AuditRow.correlation_id))).scalars())
    assert kept == ["89"]
    await audit.engine.dispose()


async def test_a_long_running_server_purges_again_the_next_day(folder: Path) -> None:
    audit = Audit(f"sqlite+aiosqlite:///{(folder / 'b.db').as_posix()}", keep_days=90)
    await audit.start()
    old = datetime.now(UTC) - timedelta(days=91)
    await audit.write(at=old, correlation_id="old", hosp_id=1, user_id=1, event="turn")
    audit.purged_on = old.date()
    await audit.write(correlation_id="new", hosp_id=1, user_id=1, event="turn")
    async with audit.session() as session:
        kept = list((await session.execute(select(AuditRow.correlation_id))).scalars())
    assert kept == ["new"]
    await audit.engine.dispose()
