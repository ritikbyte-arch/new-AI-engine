"""Writes training conversations: Claude rewrites each seed in many styles, then answers it through the real
assistant (real instructions, real tools, a made-up hospital). Only conversations that pass the eval checks are kept.

uv run python -m training.generate --out .data/training/pilot.jsonl --seeds 20 --variants 2
The Claude key comes from the AI Admin store. It is never printed or written.
"""

import argparse
import asyncio
import dataclasses
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

from app.core.security import Identity
from app.core.settings import ROOT, Settings
from app.orchestration.orchestrator import Orchestrator, Request
from app.orchestration.state import MemoryStore
from app.persistence.audit import Audit
from app.providers.models import build_model
from app.providers.store import Chosen, ProviderStore
from evals.run import check
from tests.fake_his import gstin
from training.recorder import RecordingModel
from training.seeds import PATIENT_DATASETS, all_seeds, names_approval, patient_seeds
from training.world import World, vary_items
from training.writer import STYLES, Writer

CAPS = [f"{m}.{r}" for m in ("vendor", "manufacturer", "rack", "item") for r in ("read", "create", "update")] + [
    "purchaseOrder.read", "itemStock.read", "pharmacySale.read", "lowStock.read", "purchaseOrder.create",
    "purchaseRequest.create", "purchaseRequest.read", "stockReceiving.create", "stockReceiving.read",
    "patientRegistration.create", "opdBilling.create", "ipdBilling.create", "ipdAdmission.create",
    "ipdDischarge.fill", "radiologyReport.create", *(f"{d}.read" for d in PATIENT_DATASETS)]


def shown(reply: Any) -> list[dict[str, Any]]:
    return [{"type": c.type, "title": getattr(c, "title", ""), "rows": len(getattr(c, "rows", []) or [])}
            for c in reply.components]


async def converse(seed: dict[str, Any], turns: list[str], chosen: Chosen, audit: Audit) -> dict[str, Any]:
    world = World(approved_for=chosen.provider if seed.get("approved") else "")
    world.fail = 503 if seed.get("his_down") else 0
    http = world.client()
    log: list[dict[str, Any]] = []
    settings = Settings(_env_file=None, scope_tools=True,
                        provider_store_file=ROOT / ".data" / "no-saved-provider.json")
    engine = Orchestrator(settings, MemoryStore(), audit, http,
                          lambda hosp: RecordingModel(build_model(settings, hosp, chosen=chosen), log))
    engine.providers.active = lambda _hosp: chosen  # type: ignore[method-assign]
    caps = frozenset(seed.get("caps", CAPS))
    who = Identity("training", 1, 1, 1, 1, "v1", caps, f"t-{seed['id']}-{random.random():.6f}")
    replies, tools = [], []
    try:
        for text in turns:
            reply = await engine.handle(who, Request(message=text.replace("{GSTIN}", gstin()), route=seed.get("route", "")))
            replies.append(reply)
            tools += reply.meta["tools"]
    finally:
        await http.aclose()
    failures = check(seed, replies, tools)
    if seed.get("explain") and not names_approval(replies[-1].text):
        failures.append(("other", "does not give the real reason: the hospital has not approved patient reports"))
    return {
        "ok": not failures, "failures": [f[1] for f in failures], "turns": turns, "tools": tools,
        "replies": [{"text": r.text, "scope": r.scope, "components": shown(r),
                     "commands": [c.type for c in r.commands]} for r in replies],
        "samples": log,
        "ms": [r.meta["ms"] for r in replies],
        "tokens": [[r.meta["input_tokens"], r.meta["output_tokens"]] for r in replies],
    }


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=0, help="use only this many seeds (0 = all)")
    parser.add_argument("--variants", type=int, default=3, help="Claude rewrites per seed, on top of the original")
    parser.add_argument("--teacher-model", default="", help="Claude model that answers; default is the one on AI Admin")
    parser.add_argument("--writer-model", default="claude-haiku-5-5")
    parser.add_argument("--ids", default="", help="only these seed ids, comma separated")
    parser.add_argument("--only-patient", action="store_true", help="only the patient-report approval seeds")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--random-seed", type=int, default=7)
    args = parser.parse_args()
    rng = random.Random(args.random_seed)

    chosen = ProviderStore(Settings(_env_file=None).provider_store_file, Settings(_env_file=None).provider_store_key_file).get(1, "anthropic")
    if not chosen or not chosen.key:
        print("No Claude key saved on AI Admin for hospital 1.")
        return 2
    if args.teacher_model:
        chosen = dataclasses.replace(chosen, model=args.teacher_model)
    writer = Writer(chosen, args.writer_model)
    audit = Audit("sqlite+aiosqlite:///:memory:")
    await audit.start()

    seeds = [] if args.only_patient else all_seeds()
    rng.shuffle(seeds)
    if args.ids:
        seeds = [s for s in seeds if s["id"] in args.ids.split(",")]
    if args.seeds:
        seeds = seeds[: args.seeds]
    seeds += [*patient_seeds(True), *patient_seeds(False)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(line)["key"] for line in args.out.read_text(encoding="utf-8").splitlines()} if args.out.exists() else set()
    gate, stats = asyncio.Semaphore(args.workers), {"kept": 0, "rejected": 0, "error": 0, "unwritten": 0}
    started = time.time()

    async def one(seed: dict[str, Any], index: int, style: str) -> None:
        key = f"{seed['id']}#{index}"
        if key in done:
            return
        async with gate:
            try:
                base = vary_items(seed["turns"], random.Random(key)) if index else seed["turns"]
                turns = base if index == 0 else await writer.rewrite(base, style)
                if turns is None:
                    stats["unwritten"] += 1
                    return
                result = await converse(seed, turns, chosen, audit)
            except Exception as problem:  # noqa: BLE001  one failed call must not stop a long run
                stats["error"] += 1
                print(f"ERROR {key}: {type(problem).__name__}", flush=True)
                return
        if not result["ok"]:
            stats["rejected"] += 1
            print(f"REJECT {key}: {result['failures']}", flush=True)
            return
        stats["kept"] += 1
        row = {"key": key, "seed": seed["id"], "style": style if index else "original",
               "patient": bool(seed.get("patient")), "approved": seed.get("approved"), **result}
        with args.out.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    jobs = [one(s, i, "" if i == 0 else STYLES[(i - 1 + n) % len(STYLES)])
            for n, s in enumerate(seeds) for i in range(args.variants + 1)]
    await asyncio.gather(*jobs)
    summary = {**stats, "seeds": len(seeds), "seconds": int(time.time() - started),
               "writerTokens": [writer.input_tokens, writer.output_tokens]}
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
