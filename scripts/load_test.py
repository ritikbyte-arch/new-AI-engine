"""How many chats at once this server handles, with a pretend model so no quota is spent.

uv run python -m scripts.load_test --users 200 --turns 3 --model-seconds 1 [--redis redis://127.0.0.1:6379/15]

Real: orchestrator, tools, guard, audit database, state store. Pretend: the model (it waits, then calls
list_vendors and answers) and HIS. So the result is this server's own overhead, not the provider's speed.
"""

import argparse
import asyncio
import tempfile
import time
from pathlib import Path

from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from app.core.security import Identity
from app.core.settings import Settings
from app.orchestration.orchestrator import Orchestrator, Request
from app.orchestration.state import MemoryStore, RedisStore, Store, redis_client
from app.persistence.audit import Audit
from tests.fake_his import FakeHis


async def run(users: int, turns: int, model_seconds: float, redis: str) -> int:
    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        await asyncio.sleep(model_seconds / 2)  # two model calls make one turn
        if any(isinstance(part, ToolReturnPart) for part in messages[-1].parts):
            return ModelResponse(parts=[TextPart("Vendor list neeche hai.")])
        return ModelResponse(parts=[ToolCallPart("list_vendors", {})])

    store: Store = MemoryStore()
    if redis:
        store = RedisStore(redis_client(redis), 120)

    with tempfile.TemporaryDirectory() as folder:
        audit = Audit(f"sqlite+aiosqlite:///{(Path(folder) / 'load.db').as_posix()}")
        await audit.start()
        http = FakeHis().client()
        settings = Settings(_env_file=None, tenant_daily_tokens=10**12, user_daily_tokens=10**12)
        engine = Orchestrator(settings, store, audit, http, lambda _hosp: FunctionModel(respond))
        times: list[float] = []
        failures: list[str] = []

        async def chat(user: int) -> None:
            who = Identity("load", user, 1, 1, 1, "v1", frozenset({"vendor.read"}), f"load-{user}")
            for turn in range(turns):
                started = time.monotonic()
                try:
                    reply = await engine.handle(who, Request(message=f"vendor list dikhao {turn}"))
                    if reply.scope != "supported" or not reply.components:
                        failures.append(reply.scope)
                except Exception as exc:  # noqa: BLE001 - report every failure
                    failures.append(type(exc).__name__)
                times.append(time.monotonic() - started)

        began = time.monotonic()
        await asyncio.gather(*(chat(u) for u in range(users)))
        elapsed = time.monotonic() - began
        await http.aclose()
        await audit.engine.dispose()

    times.sort()
    print(
        f"users={users} turns={len(times)} failed={len(failures)} elapsed={elapsed:.1f}s "
        f"rate={len(times) / elapsed:.0f}/s p50={times[len(times) // 2]:.2f}s "
        f"p95={times[int(0.95 * (len(times) - 1))]:.2f}s (pretend model {model_seconds:.1f}s)"
    )
    if failures:
        print("failure kinds:", sorted(set(failures)))
    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--users", type=int, default=100)
    parser.add_argument("--turns", type=int, default=3)
    parser.add_argument("--model-seconds", type=float, default=1.0)
    parser.add_argument("--redis", default="")
    args = parser.parse_args()
    return asyncio.run(run(args.users, args.turns, args.model_seconds, args.redis))


if __name__ == "__main__":
    raise SystemExit(main())
