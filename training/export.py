"""Turns recorded conversations into fine-tuning files and held-out test cases.

uv run python -m training.export --src .data/training/full.jsonl --out .data/training/dataset

train.jsonl     {"prompt", "completion"}: the exact text the local server builds, and the answer to learn
heldout.json    cases for `python -m evals.run --cases ...`; their seeds are never in train.jsonl
report.json     counts, so a run can be compared with the next one
"""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from app.orchestration.orchestrator import INSTRUCTIONS
from training.check_dataset import conversation, hindi_argument, test_questions
from training.flows import seeds as flow_seeds
from training.render import render_answer, render_prompt
from training.seeds import all_seeds, golden, patient_seeds
from training.world_reports import FULL_DATASETS

HELD_OUT_SHARE = 0.15
# "Draft bhar diya hai..." is one lesson however many orders it follows. v4.1 had 14 such sentences in 2,319 of 8,008 rows,
# and answered in words where a tool was needed. The calls before them are all kept: those differ every time.
MAX_SAME_TEXT = 45
_TWIN = re.compile(r"^flow-v5-pat(?:ok|off)-(\w+)-$")
_TITLES = {d["key"]: d["title"] for d in FULL_DATASETS}
_INTRO = INSTRUCTIONS.split("\n", 1)[0]


def held_out(seed_id: str) -> bool:
    """Decided by the seed alone, so every rewrite of one question lands on the same side."""
    if seed_id.startswith(("fix-", "ext-")):  # a noted fault is there to be learned; the outside set has its own test file
        return False
    # one patient question is asked approved and not approved, in v4.1 and v5: all of them on the side v4.1 had it
    seed_id = _TWIN.sub(r"flow-v41-patoff-\1", seed_id)
    return int(hashlib.sha256(seed_id.encode()).hexdigest(), 16) % 100 < HELD_OUT_SHARE * 100


def usable(sample: dict[str, Any]) -> bool:
    answer = sample["answer"]
    calls = answer.get("tool_calls") or []
    # a request after a tool result shows no tool list, so a call there can only be checked against the full set
    offered = {t["name"] for t in sample["tools"]}
    if sample.get("retried") or not (answer["content"].strip() or calls):
        return False
    return all(c["name"] in offered for c in calls)


def expectations(row: dict[str, Any], seed: dict[str, Any]) -> dict[str, Any]:
    """What a held-out question must get: its own case's expectations, not those of the scenario's last wording."""
    if "expect" in row:
        return dict(row["expect"])
    keep = {k: v for k, v in seed.items() if k not in ("turns", "id")}
    if "Hinglish" not in row["style"] and row["style"] != "hinglish":
        keep.pop("hinglish", None)
    return keep


def current_system(system: str) -> str:
    """Rows recorded before a rule was added to the assistant's prompt, with today's rules: serving sends today's."""
    if system.startswith(INSTRUCTIONS) or not system.startswith(_INTRO):
        return system
    last = INSTRUCTIONS.rstrip("\n").rsplit("\n", 1)[-1]
    head, found, context = system.partition(last)
    return INSTRUCTIONS.rstrip("\n") + context if found and head else system


def wrong_report(sample: dict[str, Any]) -> bool:
    """The recording hospital sent another report than the one asked for, so the answer explains a fault HIS does not have."""
    asked = ""
    for message in sample["messages"]:
        for call in message.get("tool_calls") or []:
            if call["name"] == "run_report":
                asked = _TITLES.get(str(call["arguments"].get("dataset", "")), "")
    last = sample["messages"][-1]
    if not asked or last["role"] != "tool" or last.get("name") != "run_report":
        return False
    title = str(last["content"]).split(":", 1)[0]
    return title in _TITLES.values() and title != asked


def spread(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """At most MAX_SAME_TEXT rows with the same words as the answer, taken from as many scenarios as possible."""
    turn: Counter[tuple[str, str]] = Counter()
    groups: dict[str, list[tuple[int, str, int]]] = defaultdict(list)
    for index, row in enumerate(rows):
        if row["kind"] == "text":
            key = (row["completion"], row["seed"])
            order = hashlib.sha256(row["prompt"].encode()).hexdigest()  # which ones stay does not depend on the file's order
            groups[row["completion"]].append((turn[key], order, index))
            turn[key] += 1
    drop = {index for group in groups.values() for _, _, index in sorted(group)[MAX_SAME_TEXT:]}
    return [row for index, row in enumerate(rows) if index not in drop]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--exclude", type=Path, nargs="*", default=[], help="more test questions to keep out; the golden ones always are")
    args = parser.parse_args()
    # the oldest recordings were made FROM the golden cases: 95 of 205 were in v3 and v4.1, which flattered their golden score
    taken = test_questions([*golden(), *(c for path in args.exclude for c in json.loads(path.read_text(encoding="utf-8")))])
    seeds = {s["id"]: s for s in [*flow_seeds(), *all_seeds(), *patient_seeds(True), *patient_seeds(False)]}
    rows = [json.loads(line) for src in args.src for line in src.read_text(encoding="utf-8").splitlines() if line.strip()]
    args.out.mkdir(parents=True, exist_ok=True)

    train, seen, tests, counts = [], set(), [], Counter()
    for row in rows:
        seed = seeds.get(row["seed"], {})  # an outside-set question has no seed: it is never held out
        if held_out(row["seed"]):
            tests.append({**expectations(row, seed), "id": row["key"], "turns": row["turns"]})
            counts["heldoutConversations"] += 1
            continue
        counts["trainConversations"] += 1
        for sample in row["samples"]:
            if not usable(sample):
                counts["droppedRequests"] += 1
                continue
            if wrong_report(sample):
                counts["droppedWrongReport"] += 1
                continue
            prompt = render_prompt(current_system(sample["system"]), sample["messages"], sample["tools"])
            if conversation(prompt) in taken:
                counts["droppedTestQuestions"] += 1
                continue
            if any(hindi_argument(json.dumps(c["arguments"], ensure_ascii=False), c["name"]) for c in sample["answer"].get("tool_calls") or []):
                counts["droppedHindiArgument"] += 1
                continue
            if prompt in seen:  # the same question in the same words asked twice teaches nothing new
                counts["duplicates"] += 1
                continue
            seen.add(prompt)
            kind = "tool_call" if sample["answer"].get("tool_calls") else "text"
            counts["patientApproved" if row["approved"] else "patientNotApproved"] += bool(row["patient"])
            train.append({"prompt": prompt, "completion": render_answer(sample["answer"]), "seed": row["seed"],
                          "style": row["style"], "kind": kind})
    ours = test_questions(tests)  # two scenarios can still hold the same words
    kept = [item for item in train if conversation(item["prompt"]) not in ours]
    counts["droppedTestQuestions"] += len(train) - len(kept)
    train, before = kept, len(kept)
    train = spread(train)
    counts["droppedSameSentence"] = before - len(train)
    counts.update(f"samples_{item['kind']}" for item in train)
    counts.update(item["style"] for item in train)
    with (args.out / "train.jsonl").open("w", encoding="utf-8") as fh:
        for item in train:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    (args.out / "heldout.json").write_text(json.dumps(tests, ensure_ascii=False, indent=1), encoding="utf-8")
    counts["trainSamples"] = len(train)
    counts["approxPromptTokens"] = sum(len(t["prompt"]) for t in train) // 3
    (args.out / "report.json").write_text(json.dumps(counts, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(counts, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
