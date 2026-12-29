import re

from app.persistence.audit import Audit
from training.build_flows import record
from training.flows import cases


async def test_every_kind_of_flow_passes_through_the_real_assistant() -> None:
    audit = Audit("sqlite+aiosqlite:///:memory:")
    await audit.start()
    kinds: dict[tuple[str, str], list[dict]] = {}
    for case in cases():
        # "flow-v5-stk12-" and "flow-v5-ordw3a-" are one kind each, whatever the number
        kinds.setdefault((re.sub(r"\d+[a-z]?-?$", "", case["id"]), case["lang"]), []).append(case)
    failed = {}
    for key, wordings in kinds.items():
        # some wordings are answered by HIS code before the model ("open vendor master"): a kind needs one the model handles
        why: list[str] = []
        for case in wordings:
            row, why = await record(case, f"test-{case['id']}-{key[1]}", audit)
            if row is not None:
                assert row["samples"], f"{key} recorded no model request"
                break
        else:
            failed[key] = why
    await audit.engine.dispose()
    assert not failed
