"""Audits a finished training folder before any GPU is paid for. Exits 1 on a fault that would teach something wrong.

    uv run --no-sync python -m training.check_dataset --data .data/training/dataset-v5 --exclude .data/training/exclude-v5.json

Checks: no test question (golden, held-out, outside set) in the training rows; every tool call is valid JSON for a tool the
prompt offered; no Hindi letters in a name or code sent to HIS; no "shown below" with nothing shown; every invoice value is
in the bill's text; nothing longer than the trainer keeps; no key or token.
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from app.agents.invoice_reader import Invoice
from training.ocr_text import grounded
from training.render import EOT
from training.seeds import golden

MAX_TOKENS = 8192  # finetune.py MAX_LEN
_USER = re.compile(r"<\|start_header_id\|>user<\|end_header_id\|>\n\n(.*?)<\|eot_id\|>", re.DOTALL)
_CALL = re.compile(r'\{"name": "(\w+)", "parameters": (\{.*\})\}', re.DOTALL)
_SECRET = re.compile(r"sk-[A-Za-z0-9_-]{16,}|AIza[\w-]{20,}|-----BEGIN|\beyJ[\w-]{20,}\.")
_HINDI = re.compile(r"[ऀ-ॿ]")
_SHOWN = re.compile(r"(?i)\bneeche (hai|hain|dekh)|\bhere (is|are) the\b|नीचे (है|हैं|देख)")
_FREE_TEXT = {"search_help", "decline"}


def tokens(text: str) -> int:
    """An upper estimate for Llama 3.2: it takes 4.2 letters a token, and a Hindi letter one at most."""
    hindi = len(_HINDI.findall(text))
    return int((len(text) - hindi) / 4 + hindi)


def last_question(prompt: str) -> str:
    """The user's words, without the tool list and the context block that serving puts before them ("User: ...")."""
    asked = _USER.findall(prompt)
    return str(asked[-1]).rsplit("\nUser: ", 1)[-1].strip() if asked else ""


def conversation(prompt: str) -> tuple[str, ...]:
    """Everything the user said up to this answer, for comparing with a test case's turns."""
    return tuple(said.rsplit("\nUser: ", 1)[-1].strip().lower() for said in _USER.findall(prompt))


def test_questions(held: list[dict[str, Any]]) -> set[tuple[str, ...]]:
    """Whole conversations: "rehne do" alone is in many chats, and only the same chat is the same question."""
    return {tuple(t.strip().lower() for t in c["turns"]) for c in held if not str(c.get("id", "")).startswith("fix-")}


def hindi_argument(call: str, name: str) -> bool:
    """HIS stores names in English letters: "शर्मा" finds nothing there."""
    return name not in _FREE_TEXT and bool(_HINDI.search(call))


def audit(rows: list[dict[str, Any]], held: list[dict[str, Any]]) -> tuple[Counter[str], dict[str, list[str]]]:
    counts: Counter[str] = Counter()
    faults: dict[str, list[str]] = {}
    taken = test_questions(held)

    def fault(name: str, row: dict[str, Any], detail: str = "") -> None:
        faults.setdefault(name, []).append(f"{row['seed']}: {detail}"[:200])

    for row in rows:
        prompt, answer = row["prompt"], row["completion"]
        counts[row["kind"]] += 1
        if not answer.endswith(EOT) or not answer.removesuffix(EOT).strip():
            fault("empty or unfinished answer", row)
        if tokens(prompt + answer) > MAX_TOKENS:
            fault("too long for the trainer", row, str(tokens(prompt + answer)))
        if _SECRET.search(prompt + answer):
            fault("looks like a key", row)
        body = answer.removesuffix(EOT)
        question = last_question(prompt)
        if row["kind"] == "extract":
            fields = json.loads(body)
            Invoice.model_validate(fields)
            if fields and grounded(fields, question)[1] < 1 and any(k != "unreadable" for k in fields):
                fault("invoice value not in the text", row)
            continue
        if conversation(prompt) in taken:
            fault("test question in training", row, question)
        if row["kind"] == "tool_call":
            found = _CALL.findall(body)
            if not found:
                fault("tool call that does not parse", row, body)
            for name, raw in found[:1]:
                counts[f"call {name}"] += 1
                if f'"name":"{name}"' not in prompt and "<|start_header_id|>ipython" not in prompt:
                    fault("tool not offered", row, name)
                if hindi_argument(raw, name):
                    fault("Hindi letters sent to HIS", row, raw)
        elif _SHOWN.search(body) and "<|start_header_id|>ipython" not in prompt:
            fault("says shown with no result", row, body)
    return counts, faults


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--exclude", type=Path, nargs="*", default=[])
    args = parser.parse_args()
    rows = [json.loads(line) for line in (args.data / "train.jsonl").read_text(encoding="utf-8").splitlines() if line]
    held = golden() + json.loads((args.data / "heldout.json").read_text(encoding="utf-8"))
    for path in args.exclude:
        held += json.loads(path.read_text(encoding="utf-8"))
    counts, faults = audit(rows, held)
    print(json.dumps({"rows": len(rows), "counts": dict(counts.most_common()), "testQuestionsChecked": len(held),
                      "faults": {k: {"rows": len(v), "examples": v[:6]} for k, v in faults.items()}}, ensure_ascii=False, indent=1))
    return 1 if faults else 0


if __name__ == "__main__":
    sys.exit(main())
