"""Records `training.flows` through the real assistant, with the written answer standing in for the model.

uv run python -m training.build_flows --out .data/training/flows.jsonl [--exclude questions.json]
No key, no network: the hospital is made up and no model is called.
--exclude: a JSON list with "turns"; those sentences are left out so they stay a fair test.
"""

import argparse
import asyncio
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from app.core.security import Identity
from app.core.settings import ROOT, Settings
from app.orchestration import lay_reports, screens
from app.orchestration.orchestrator import Orchestrator, Request
from app.orchestration.state import MemoryStore
from app.persistence.audit import Audit
from evals.run import check
from tests.fake_his import FakeHis, gstin
from training import external
from training.flows import cases
from training.generate import CAPS
from training.recorder import RecordingModel
from training.seeds import golden
from training.world import World


async def record(case: dict[str, Any], key: str, audit: Audit) -> tuple[dict[str, Any] | None, list[str]]:
    """The training row, or None with what failed."""
    lay_reports.ENABLED = screens.ENABLED = False  # the model must learn these calls; in chat, code answers first
    try:
        return await _record(case, key, audit)
    finally:
        lay_reports.ENABLED = screens.ENABLED = True


async def _record(case: dict[str, Any], key: str, audit: Audit) -> tuple[dict[str, Any] | None, list[str]]:
    queue: list[Any] = []

    def answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        step = queue.pop(0) if queue else ""
        if isinstance(step, str):
            return ModelResponse(parts=[TextPart(step)])
        offered = {t.name for t in info.function_tools}
        missing = [name for name, _ in step if name not in offered]
        if missing:
            raise LookupError(f"not offered: {missing}")
        return ModelResponse(parts=[ToolCallPart(name, args) for name, args in step])

    # the noted faults name records of the test hospital; the rest use the larger made-up one
    world = World() if case.get("world", True) else FakeHis()
    http = world.client()
    log: list[dict[str, Any]] = []
    settings = Settings(_env_file=None, scope_tools=True,
                        provider_store_file=ROOT / ".data" / "no-saved-provider.json")
    engine = Orchestrator(settings, MemoryStore(), audit, http,
                          lambda _hosp: RecordingModel(FunctionModel(answer), log))
    # a case may say which rights the user has (a refusal needs one who lacks them)
    who = Identity("training", 1, 1, 1, 1, "v1", frozenset(case.get("caps", CAPS)), key)
    replies, tools = [], []
    try:
        for text, steps in zip(case["turns"], case["steps"], strict=True):
            queue[:] = steps
            reply = await engine.handle(who, Request(message=text.replace("{GSTIN}", gstin()), route=case.get("route", "")))
            replies.append(reply)
            tools += reply.meta["tools"]
    except LookupError as problem:  # the tool this needs was not offered for these words
        return None, [str(problem)]
    finally:
        await http.aclose()
    failures = [detail for _, detail in check(case, replies, tools)]
    if replies[-1].scope == "temporary_failure":
        failures.append("the turn failed")
    if failures:
        return None, failures
    return {"key": key, "seed": case["id"], "style": case["lang"], "patient": False, "approved": None,
            "turns": case["turns"], "samples": log}, []


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--exclude", type=Path, default=None)
    parser.add_argument("--external", type=Path, default=None, help="folder of an outside question set (training/external.py)")
    parser.add_argument("--heldout-out", type=Path, default=None, help="write the outside set's test questions here")
    parser.add_argument("--only", default="", help="build only the scenarios whose id starts with this, e.g. flow-item-")
    args = parser.parse_args()
    held = golden() + (json.loads(args.exclude.read_text(encoding="utf-8")) if args.exclude else [])
    taken = {turn.strip().lower() for c in held if not c.get("id", "").startswith("fix-") for turn in c["turns"]}

    audit = Audit("sqlite+aiosqlite:///:memory:")
    await audit.start()
    rows, rejected, counts, skipped = [], [], Counter(), 0
    extra = external.cases(args.external) if args.external else []
    if args.external and args.heldout_out:
        args.heldout_out.write_text(json.dumps(external.held_out(args.external), ensure_ascii=False, indent=1), encoding="utf-8")
    for index, case in enumerate([*cases(), *extra]):
        if not case["id"].startswith(args.only):
            continue
        if not case["id"].startswith("fix-") and case["turns"][-1].strip().lower() in taken:
            skipped += 1
            continue
        row, failures = await record(case, f"{case['id']}#{index}", audit)
        if row is None:
            rejected.append({"id": case["id"], "turns": case["turns"], "why": failures})
            continue
        rows.append(row)
        counts[case["lang"]] += 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    args.out.with_suffix(".rejected.json").write_text(json.dumps(rejected, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"kept": len(rows), "rejected": len(rejected), "skippedAsTestQuestions": skipped,
                      "byLanguage": counts,
                      "rejectedBy": Counter(r["id"].rstrip("0123456789") for r in rejected)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
