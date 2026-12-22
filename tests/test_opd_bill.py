"""OPD billing: the screen loads the patient and prices the services; the UHID never reaches the model."""

import json
from typing import Any

from app.orchestration.orchestrator import Orchestrator, Request
from tests.conftest import Script, identity
from tests.fake_his import FakeHis

CASHIER = frozenset({"opdBilling.create"})
BILL = ("draft_opd_bill", {"services": ["CBC", "Consultation"], "doctor": "Sharma"})
SAID = "UHID GWT/2026/00123 ka OPD bill banao Dr Sharma, CBC aur consultation"


def patched(reply: Any) -> dict[str, str]:
    patch = next(c for c in reply.commands if c.type == "patch_fields")
    assert patch.form_id == "opdBillingForm"
    return dict(patch.values)


async def test_the_bill_is_put_on_the_screen_and_the_uhid_reaches_no_model(
    engine: Orchestrator, script: Script, his: FakeHis
) -> None:
    script.steps = [[BILL], "OPD Billing screen par bhar diya. Payment check karke Save dabaiye."]

    reply = await engine.handle(identity(CASHIER), Request(SAID))

    assert next(c for c in reply.commands if c.type == "navigate").route == "opd-billing"
    values = patched(reply)
    assert (values["uhid"], values["doctorId"]) == ("GWT/2026/00123", "9")
    assert [x["serviceItemId"] for x in json.loads(values["services"])] == [801, 802]
    assert "00123" not in " ".join(script.seen) and reply.meta["private"] is True
    kept = (await engine.store.load(identity(CASHIER).scope_key)).model_dump_json()
    assert "00123" not in kept and not any(c.type == "confirm_card" for c in reply.components)
    assert his.prepared == []


async def test_adding_a_service_keeps_the_patient_on_screen(
    engine: Orchestrator, script: Script, his: FakeHis
) -> None:
    script.steps = [[BILL], "Bhar diya."]
    first = await engine.handle(identity(CASHIER), Request(SAID))
    script.steps = [[("draft_opd_bill", {"services": ["CBC", "Consultation", "X-Ray"]})], "Jod diya."]
    second = await engine.handle(identity(CASHIER), Request("x-ray bhi add karo"))

    a = next(c for c in first.commands if c.type == "patch_fields")
    b = next(c for c in second.commands if c.type == "patch_fields")
    assert (a.draft_id, b.version) == (b.draft_id, a.version + 1) and patched(second)["uhid"] == ""
    assert "OPD bill on screen" in script.seen[-2]


async def test_billing_needs_the_opd_billing_screen(engine: Orchestrator, script: Script, his: FakeHis) -> None:
    script.steps = [[BILL], "Permission nahi hai."]

    reply = await engine.handle(identity(), Request(SAID))

    assert "opd/billDraft" not in his.calls and reply.commands == []


IPD = frozenset({"ipdBilling.create"})
ADD = ("draft_ipd_services", {"services": ["CBC", "X-Ray"]})


async def test_ipd_services_go_to_the_open_patient_and_nobody_is_named(
    engine: Orchestrator, script: Script, his: FakeHis
) -> None:
    script.steps = [[ADD], "Jod diye. Check karke Save dabaiye."]

    reply = await engine.handle(identity(IPD), Request("CBC aur X-Ray add karo", route="ipd-billing"))

    patch = next(c for c in reply.commands if c.type == "patch_fields")
    assert patch.form_id == "ipdBillingForm" and set(patch.values) == {"services"}
    assert [x["serviceItemId"] for x in json.loads(patch.values["services"])] == [801, 802]
    assert not any(c.type in ("navigate", "confirm_card") for c in reply.commands) and his.prepared == []


async def test_ipd_services_need_the_ipd_billing_right(engine: Orchestrator, script: Script, his: FakeHis) -> None:
    script.steps = ["Access nahi hai."]

    reply = await engine.handle(identity(), Request("CBC add karo", route="ipd-billing"))

    assert reply.commands == [] and "opd/billDraft" not in his.calls


async def test_when_hls_cannot_fill_the_bill_the_user_is_told_the_real_reason(
    engine: Orchestrator, script: Script, his: FakeHis
) -> None:
    his.opd_problems = ['Which doctor is "Sharma"? Dr. Sharma A, Dr. Sharma B']
    # a small model once said "the draft is on the screen" here although nothing was filled
    script.steps = [[BILL], "Draft screen par hai, check karke aap Save dabayein."]

    reply = await engine.handle(identity(CASHIER), Request(SAID))

    assert reply.text.startswith("Screen par nahi bhar paya:")
    assert 'Which doctor is "Sharma"?' in reply.text
    assert reply.commands == []


async def test_a_bill_asked_without_a_uhid_says_so_instead_of_claiming_a_draft(
    engine: Orchestrator, script: Script, his: FakeHis
) -> None:
    """Live chat 2026-12-21: "IPD bill me CBC add karo" got "Draft screen par hai" with no page and no card."""
    script.steps = [[("draft_opd_bill", {"services": ["CBC"]})], "Draft screen par hai, check karke aap Save dabayein."]

    reply = await engine.handle(identity(CASHIER), Request("CBC aur X ray chest add krdo"))

    assert reply.commands == [] and "UHID" in reply.text
    assert "Draft screen par hai" not in reply.text
    assert his.prepared == []
