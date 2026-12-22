"""Turns recorded conversations into fine-tuning files and held-out test cases.

uv run python -m training.export --src .data/training/full.jsonl --out .data/training/dataset

train.jsonl     {"prompt", "completion"}: the exact text the local server builds, and the answer to learn
heldout.json    cases for `python -m evals.run --cases ...`; their seeds are never in train.jsonl
report.json     counts, so a run can be compared with the next one
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from training.flows import seeds as flow_seeds
from training.render import render_answer, render_prompt
from training.seeds import all_seeds, patient_seeds

HELD_OUT_SHARE = 0.15


def held_out(seed_id: str) -> bool:
    """Decided by the seed alone, so every rewrite of one question lands on the same side."""
    if seed_id.startswith(("fix-", "ext-")):  # a noted fault is there to be learned; the outside set has its own test file
        return False
    return int(hashlib.sha256(seed_id.encode()).hexdigest(), 16) % 100 < HELD_OUT_SHARE * 100


def usable(sample: dict[str, Any]) -> bool:
    answer = sample["answer"]
    calls = answer.get("tool_calls") or []
    # a request after a tool result shows no tool list, so a call there can only be checked against the full set
    offered = {t["name"] for t in sample["tools"]}
    if sample.get("retried") or not (answer["content"].strip() or calls):
        return False
    return all(c["name"] in offered for c in calls)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    seeds = {s["id"]: s for s in [*flow_seeds(), *all_seeds(), *patient_seeds(True), *patient_seeds(False)]}
    rows = [json.loads(line) for src in args.src for line in src.read_text(encoding="utf-8").splitlines() if line.strip()]
    args.out.mkdir(parents=True, exist_ok=True)

    train, seen, tests, counts = [], set(), [], Counter()
    for row in rows:
        seed = seeds.get(row["seed"], {})  # an outside-set question has no seed: it is never held out
        if held_out(row["seed"]):
            tests.append({**{k: v for k, v in seed.items() if k not in ("turns", "id")}, "id": row["key"],
                          "turns": row["turns"]})
            counts["heldoutConversations"] += 1
            continue
        counts["trainConversations"] += 1
        for sample in row["samples"]:
            if not usable(sample):
                counts["droppedRequests"] += 1
                continue
            prompt = render_prompt(sample["system"], sample["messages"], sample["tools"])
            if prompt in seen:  # the same question in the same words asked twice teaches nothing new
                counts["duplicates"] += 1
                continue
            seen.add(prompt)
            kind = "tool_call" if sample["answer"].get("tool_calls") else "text"
            counts[f"samples_{kind}"] += 1
            counts["patientApproved" if row["approved"] else "patientNotApproved"] += bool(row["patient"])
            counts[row["style"]] += 1
            train.append({"prompt": prompt, "completion": render_answer(sample["answer"]), "seed": row["seed"],
                          "style": row["style"], "kind": kind})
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
