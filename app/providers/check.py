"""One tiny tool call to see whether a saved provider works for the assistant."""

import asyncio
import time

from pydantic_ai import Agent
from pydantic_ai.exceptions import ModelAPIError, ModelHTTPError
from pydantic_ai.usage import UsageLimits

from app.core.settings import Settings
from app.providers.models import build_model, model_settings, seconds_to_answer
from app.providers.store import Chosen

# the provider's own words may repeat part of the key, so only these sentences leave this module
_BY_STATUS = {
    401: "The API key was rejected.",
    403: "The API key was rejected, or it has no access to this model.",
    404: "The model name was not found at this provider.",
    429: "The provider's rate or credit limit is reached.",
}


async def test_provider(settings: Settings, hosp_id: int, chosen: Chosen) -> dict[str, object]:
    called: list[bool] = []

    def ping() -> str:
        """Connection test. Call this once, then answer OK."""
        called.append(True)
        return "pong"

    started = time.monotonic()
    try:
        agent: Agent[None, str] = Agent(build_model(settings, hosp_id, chosen=chosen), tools=[ping])
        async with asyncio.timeout(seconds_to_answer(settings, chosen)):
            await agent.run(
                "Call the ping tool once, then reply with OK.",
                model_settings=model_settings(settings, chosen),
                usage_limits=UsageLimits(request_limit=3),
            )
        ok = bool(called)
        message = (
            "Connected. The model answered and can use tools."
            if ok
            else "The model answered but did not use the tool, so it cannot run the assistant."
        )
    except ModelHTTPError as exc:
        ok, message = False, _BY_STATUS.get(exc.status_code, f"The provider answered with error {exc.status_code}.")
    except ModelAPIError:
        ok, message = False, "Could not reach the provider. Check the address and that it is running."
    except TimeoutError:
        ok, message = False, "The model did not answer in time."
    except Exception as exc:  # noqa: BLE001 - any failure is a test result, not a server error
        ok, message = False, f"Could not connect ({type(exc).__name__})."
    return {"ok": ok, "message": message, "ms": int((time.monotonic() - started) * 1000)}
