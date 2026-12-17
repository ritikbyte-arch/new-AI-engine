import json

from fastapi.testclient import TestClient

from app.core.settings import Settings
from app.main import create_app
from app.main import identity as signed_in
from app.persistence.audit import Audit
from tests.conftest import identity


async def test_overview_is_per_hospital_and_masked() -> None:
    audit = Audit("sqlite+aiosqlite:///:memory:")
    await audit.start()
    turn = {"user": "[PHONE_1] wala vendor", "reply": "Ye lijiye.", "tools": ["search_vendor"], "scope": "supported"}
    for hosp, ms in ((1, 1000), (1, 3000), (2, 9000)):
        await audit.write(
            correlation_id="c", hosp_id=hosp, user_id=7, event="turn", detail=json.dumps(turn),
            provider="m", input_tokens=100, output_tokens=10, duration_ms=ms,
        )
    await audit.write(correlation_id="c", hosp_id=1, user_id=7, event="error", detail="Boom")
    await audit.write(correlation_id="c", hosp_id=1, user_id=7, event="feedback",
                      detail=json.dumps({"rating": "down", "question": "call 9829012345", "note": "wrong"}))

    view = await audit.overview(1)

    assert (view["turns"], view["errors"], view["inputTokens"], view["outputTokens"]) == (2, 1, 200, 20)
    assert (view["p50Ms"], view["p95Ms"]) == (1000, 3000)
    assert view["tools"] == [{"name": "search_vendor", "count": 2}]
    assert view["feedback"]["down"] == 1
    assert "9829012345" not in json.dumps(view)
    assert view["recent"][0]["question"].startswith("[PHONE_1]")
    await audit.engine.dispose()


def test_overview_refuses_a_user_without_the_admin_capability() -> None:
    app = create_app(Settings(redis_url="memory://"))
    app.dependency_overrides[signed_in] = lambda: identity()
    client = TestClient(app)
    assert client.get("/v1/admin/overview").status_code == 403
