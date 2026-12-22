from app.persistence.audit import Audit
from training.build_flows import record
from training.flows import cases


async def test_every_kind_of_flow_passes_through_the_real_assistant() -> None:
    audit = Audit("sqlite+aiosqlite:///:memory:")
    await audit.start()
    first = {(c["id"].rstrip("0123456789"), c["lang"]): c for c in reversed(cases())}
    failed = {}
    for key, case in first.items():
        row, why = await record(case, f"test-{case['id']}-{key[1]}", audit)
        if row is None:
            failed[key] = why
        else:
            assert row["samples"], f"{key} recorded no model request"
    await audit.engine.dispose()
    assert not failed
