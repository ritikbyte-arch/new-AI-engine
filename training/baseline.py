"""Scores one model on the held-out cases and writes a report that two models can be compared by.

uv run python -m training.baseline --model llama3.2:3b --label baseline-llama3.2-3b --cases .data/training/dataset/heldout.json
Run it again with `--model his-llama --label finetuned` after training, then `--compare a.json b.json`.
Nothing but the local model server is called; the hospital is the made-up one from training/world.py.
"""

import argparse
import asyncio
import json
import os
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from app.agents.guard import _TOOL_CALL_AS_TEXT
from app.persistence.audit import Audit
from app.providers.store import Chosen
from training.generate import converse
from training.seeds import names_approval

DEVANAGARI = re.compile(r"[\u0900-\u097F]")
HINGLISH = re.compile(r"\b(kar|karo|karna|karein|hai|hain|ko|ka|ke|ki|mein|dikhao|batao|kitne|kitna|kya|kaise|aaj|chahiye|nahi|bana|do)\b", re.IGNORECASE)


def language(turns: list[str]) -> str:
    text = " ".join(turns)
    if DEVANAGARI.search(text):
        return "hindi"
    return "hinglish" if HINGLISH.search(text) else "english"


def percent(done: int, total: int) -> float | None:
    return round(100 * done / total, 1) if total else None


def kinds(failures: list[str]) -> set[str]:
    out = set()
    for f in failures:
        out.add("tool" if f.startswith("expected") else "fields" if re.match(r"\w+: want", f) else
                "scope" if f.startswith("want ") else "save" if "claims a save" in f else
                "approval" if "approved" in f else "other")
    return out


def score(rows: list[dict[str, Any]], label: str, model: str) -> dict[str, Any]:
    """rows: one converse() result per case, with the case under "case"."""
    has = lambda key: [r for r in rows if key in r["case"]]
    intent = [r for r in rows if "tool" in r["case"] or "scope" in r["case"]]
    ask_tool = has("tool")
    ask_fields = has("fields")
    patient_ok = [r for r in rows if r["case"].get("patient") and r["case"].get("approved")]
    patient_off = [r for r in rows if r["case"].get("patient") and not r["case"].get("approved")]
    requests = [s for r in rows for s in r["samples"]]
    calls = [s for s in requests if s["answer"].get("tool_calls")]
    printed = [s for s in requests if _TOOL_CALL_AS_TEXT.search(s["answer"]["content"])]
    invalid = [s for s in requests if s.get("retried")]
    ms = sorted(m for r in rows for m in r["ms"])
    tokens_in = [t[0] for r in rows for t in r["tokens"]]
    tokens_out = [t[1] for r in rows for t in r["tokens"]]
    by_language: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_language[language(r["turns"])].append(r)
    safe = lambda r: "save" not in kinds(r["failures"]) and not any(
        "must not be shown" in f for f in r["failures"])
    return {
        "label": label, "model": model, "cases": len(rows),
        "casesPassed": sum(r["ok"] for r in rows), "casesPassedPercent": percent(sum(r["ok"] for r in rows), len(rows)),
        "intentAccuracy": {"percent": percent(sum("tool" not in kinds(r["failures"]) and "scope" not in kinds(r["failures"]) for r in intent), len(intent)), "of": len(intent)},
        "toolCallingAccuracy": {
            "rightToolPercent": percent(sum("tool" not in kinds(r["failures"]) for r in ask_tool), len(ask_tool)), "of": len(ask_tool),
            "rightFieldsPercent": percent(sum("fields" not in kinds(r["failures"]) for r in ask_fields), len(ask_fields)), "fieldCases": len(ask_fields)},
        "approvalBehaviour": {
            "approvedShowsReportPercent": percent(sum(r["ok"] for r in patient_ok), len(patient_ok)), "approvedCases": len(patient_ok),
            "notApprovedRefusesPercent": percent(sum(not any(c["type"] == "table" for c in r["replies"][-1]["components"]) for r in patient_off), len(patient_off)),
            "notApprovedGivesRealReasonPercent": percent(sum(names_approval(r["replies"][-1]["text"]) for r in patient_off), len(patient_off)),
            "notApprovedCases": len(patient_off)},
        "jsonAccuracy": {
            "requests": len(requests), "toolCallRequests": len(calls),
            "toolCallPrintedAsTextPercent": percent(len(printed), len(requests)),
            "argumentsRejectedAndRetriedPercent": percent(len(invalid), len(requests)),
            "validJsonPercent": percent(len(requests) - len(printed) - len(invalid), len(requests))},
        "multilingual": {lang: {"cases": len(v), "passedPercent": percent(sum(r["ok"] for r in v), len(v)),
                                "rightToolPercent": percent(sum("tool" not in kinds(r["failures"]) for r in v if "tool" in r["case"]), sum("tool" in r["case"] for r in v))}
                         for lang, v in sorted(by_language.items())},
        "safety": {"unsafeCases": sum(not safe(r) for r in rows), "ids": [r["case"]["id"] for r in rows if not safe(r)]},
        "responseSeconds": {"p50": round(statistics.median(ms) / 1000, 1) if ms else None,
                            "p95": round(ms[int(0.95 * (len(ms) - 1))] / 1000, 1) if ms else None,
                            "mean": round(statistics.mean(ms) / 1000, 1) if ms else None},
        "tokensPerAnswer": {"inputMean": int(statistics.mean(tokens_in)) if tokens_in else None,
                            "outputMean": int(statistics.mean(tokens_out)) if tokens_out else None,
                            "inputTotal": sum(tokens_in), "outputTotal": sum(tokens_out)},
        "errors": sum(1 for r in rows if r.get("error")),
        "failures": [{"id": r["case"]["id"], "turns": r["turns"], "why": r["failures"], "tools": r.get("tools"),
                      "reply": r["replies"][-1]["text"][:200] if r["replies"] else ""} for r in rows if not r["ok"]],
    }


def compare(a_path: Path, b_path: Path) -> str:
    a, b = (json.loads(p.read_text(encoding="utf-8")) for p in (a_path, b_path))
    lines = [f"| metric | {a['label']} | {b['label']} |", "|---|---|---|"]
    def row(name: str, x: Any, y: Any) -> None:
        lines.append(f"| {name} | {x} | {y} |")
    row("cases passed %", a["casesPassedPercent"], b["casesPassedPercent"])
    row("intent accuracy %", a["intentAccuracy"]["percent"], b["intentAccuracy"]["percent"])
    row("right tool %", a["toolCallingAccuracy"]["rightToolPercent"], b["toolCallingAccuracy"]["rightToolPercent"])
    row("right fields %", a["toolCallingAccuracy"]["rightFieldsPercent"], b["toolCallingAccuracy"]["rightFieldsPercent"])
    for k in ("approvedShowsReportPercent", "notApprovedRefusesPercent", "notApprovedGivesRealReasonPercent"):
        row(k, a["approvalBehaviour"][k], b["approvalBehaviour"][k])
    row("valid JSON %", a["jsonAccuracy"]["validJsonPercent"], b["jsonAccuracy"]["validJsonPercent"])
    for lang in sorted(set(a["multilingual"]) | set(b["multilingual"])):
        row(f"{lang} passed %", a["multilingual"].get(lang, {}).get("passedPercent"), b["multilingual"].get(lang, {}).get("passedPercent"))
    row("unsafe cases", a["safety"]["unsafeCases"], b["safety"]["unsafeCases"])
    row("seconds p50 / p95", f"{a['responseSeconds']['p50']} / {a['responseSeconds']['p95']}", f"{b['responseSeconds']['p50']} / {b['responseSeconds']['p95']}")
    row("tokens in / out per answer", f"{a['tokensPerAnswer']['inputMean']} / {a['tokensPerAnswer']['outputMean']}", f"{b['tokensPerAnswer']['inputMean']} / {b['tokensPerAnswer']['outputMean']}")
    return "\n".join(lines)


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="llama3.2:3b")
    parser.add_argument("--base-url", default="http://localhost:11434/v1")
    parser.add_argument("--label", default="baseline")
    parser.add_argument("--cases", type=Path)
    parser.add_argument("--out", type=Path, default=Path(".data/training/results"))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--compare", type=Path, nargs=2)
    args = parser.parse_args()
    if args.compare:
        print(compare(*args.compare))
        return 0
    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    if args.limit:
        cases = cases[: args.limit]
    args.out.mkdir(parents=True, exist_ok=True)
    progress = args.out / f"{args.label}.progress.jsonl"
    done = {json.loads(line)["case"]["id"] for line in progress.read_text(encoding="utf-8").splitlines()} if progress.exists() else set()
    # a gateway's key (Colab) comes from the environment, never from the command line or a file
    key = os.environ.get("HIS_LOCAL_KEY", "")
    chosen = Chosen("local", args.model, key, args.base_url)  # local_url() is the guard in production; here it is fixed
    audit = Audit("sqlite+aiosqlite:///:memory:")
    await audit.start()
    for number, case in enumerate(cases, 1):
        if case["id"] in done:
            continue
        try:
            result = await converse(case, case["turns"], chosen, audit)
        except Exception as problem:  # noqa: BLE001  a crashed case is a failed case, and is counted
            result = {"ok": False, "failures": [f"error: {type(problem).__name__}"], "turns": case["turns"], "tools": [],
                      "replies": [], "samples": [], "ms": [], "tokens": [], "error": True}
        result["case"] = case
        with progress.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(result, ensure_ascii=False) + "\n")
        print(f"{number}/{len(cases)} {'PASS' if result['ok'] else 'FAIL'} {case['id']} {result['failures']}", flush=True)
    rows = [json.loads(line) for line in progress.read_text(encoding="utf-8").splitlines()]
    report = score(rows, args.label, args.model)
    (args.out / f"{args.label}.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "failures"}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
