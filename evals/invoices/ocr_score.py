"""Scores a reader's text against the exact answers of the synthetic bills: is each printed value found in what it read?

    uv run --no-sync python -m evals.invoices.ocr_score --ocr .data/tmp/ocr-trial.json --split test

This measures the OCR step alone (did the text keep the number, date, batch, GSTIN), before any model turns it into
fields. Synthetic bills only (training/invoice_synth.py); nothing real is read here.
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

HEADER = ("vendor_name", "vendor_gstin", "vendor_dl_no", "vendor_phone", "invoice_no", "invoice_date", "buyer_name",
          "grand_total")
LINE = ("name", "hsn", "pack", "qty", "batch", "expiry", "mrp", "rate", "amount")


def squash(text: str) -> str:
    """Letters and digits only, upper case: a column gap, a comma or a changed dash must not count as a miss."""
    return re.sub(r"[^0-9A-Z]", "", text.upper())


def wanted(answer: dict[str, Any]) -> list[tuple[str, str]]:
    """(kind, value) for every printed value in the answer that is not covered or empty."""
    out = [(key, str(answer[key])) for key in HEADER if answer.get(key)]
    for line in answer.get("lines", []):
        out += [(f"line.{key}", str(line[key])) for key in LINE if line.get(key)]
    return out


def score(texts: dict[str, str], rows: list[dict[str, Any]]) -> dict[str, Any]:
    found: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    layout: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    sideways: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for row in rows:
        if row["image"] not in texts:
            continue
        seen = squash(texts[row["image"]])
        for kind, value in wanted(row["answer"]):
            hit = int(bool(squash(value)) and squash(value) in seen)
            for bucket in (found[kind], layout[row["layout"]], sideways["sideways" if row["photo"]["turn"] else "upright"]):
                bucket[0] += hit
                bucket[1] += 1
    pct = lambda pair: round(100 * pair[0] / pair[1], 1) if pair[1] else None
    total = [sum(v[0] for v in found.values()), sum(v[1] for v in found.values())]
    return {"images": len([r for r in rows if r["image"] in texts]), "values": total[1], "recall": pct(total),
            "byField": {k: pct(v) for k, v in sorted(found.items())}, "byLayout": {k: pct(v) for k, v in sorted(layout.items())},
            "byTurn": {k: pct(v) for k, v in sorted(sideways.items())}}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ocr", type=Path, required=True, help="the {image: text} file the reader wrote")
    parser.add_argument("--split", default="test")
    parser.add_argument("--src", type=Path, default=Path(".data/training/invoice-vision"))
    args = parser.parse_args()
    texts = json.loads(args.ocr.read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (args.src / f"{args.split}.jsonl").read_text(encoding="utf-8").splitlines() if line]
    print(json.dumps(score(texts, rows), indent=1))


if __name__ == "__main__":
    main()
