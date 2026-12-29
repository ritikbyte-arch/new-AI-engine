"""How well a model turns OCR text into invoice fields: the right value in the right field, line by line.

    uv run --no-sync python -m evals.invoices.text_fields --local http://localhost:11500/v1 --bills 20
    uv run --no-sync python -m evals.invoices.text_fields --local ... --ocr .data/tmp/kaggle-ocr.json   (real OCR text)

`ocr_score` only asks whether a value appears somewhere in a text; a batch number filed under expiry passes there and
fails here. Bills: written ones no training set holds (training/ocr_text.py, seeds from 500_000), or the drawn test
bills' real OCR text with --ocr. Synthetic bills only. The model's key comes from AI Admin's local entry (or the
HIS_MODEL_KEY environment variable) and is never printed.
"""

import argparse
import asyncio
import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import httpx

from app.core.settings import get_settings
from app.providers.store import ProviderStore
from training import ocr_text
from training.invoice_text_rows import MAX_TEXT, SYSTEM

TEST_SEED = 500_000  # training's written bills start at 600_000
HEAD = ("vendor_name", "vendor_gstin", "invoice_no", "invoice_date", "grand_total")
LINE = ("name", "hsn", "pack", "qty", "free", "batch", "expiry", "mrp", "rate", "disc_pct", "amount")


def same(got: object, want: object) -> bool:
    """Equal as printed; 51964.0 equals 51964.00 and "10 S" equals "10's"."""
    a, b = str(got or "").strip(), str(want or "").strip()
    try:
        return abs(float(a.replace(",", "")) - float(b.replace(",", ""))) < 0.005
    except ValueError:
        return re.sub(r"\W", "", a).upper() == re.sub(r"\W", "", b).upper()


def score(answers: list[tuple[dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
    """(what the model gave, what is right) per bill. `invented`: a value given where the right answer leaves it out."""
    fields: dict[str, list[bool]] = defaultdict(list)
    lines_right = invented = 0

    def compare(prefix: str, keys: tuple[str, ...], got: dict[str, Any], want: dict[str, Any]) -> None:
        nonlocal invented
        for key in keys:
            if want.get(key):
                fields[prefix + key].append(same(got.get(key), want[key]))
            elif got.get(key) not in (None, "", 0, "0"):
                invented += 1

    for got, want in answers:
        compare("", HEAD, got, want)
        given = got.get("lines") or []
        rows = [row if isinstance(row, dict) else {} for row in given] if isinstance(given, list) else []
        right = want.get("lines", [])
        lines_right += len(rows) == len(right)
        for i, line in enumerate(right):
            compare("line.", LINE, rows[i] if i < len(rows) else {}, line)
        invented += sum(bool(row.get("name")) for row in rows[len(right):])
    every = [hit for hits in fields.values() for hit in hits]
    return {"bills": len(answers), "lineCountRight": lines_right, "values": len(every), "invented": invented,
            "right": round(100 * sum(every) / len(every), 1) if every else None,
            "byField": {k: round(100 * sum(v) / len(v)) for k, v in fields.items()}}


def bills(args: argparse.Namespace) -> list[tuple[str, dict[str, Any]]]:
    if not args.ocr:
        return [(s.text, s.answer) for s in (ocr_text.make(TEST_SEED + i) for i in range(args.bills))]
    texts = json.loads(args.ocr.read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (args.src / "test.jsonl").read_text(encoding="utf-8").splitlines() if line]
    # what the OCR lost is not the model's fault: only what the text holds is asked for
    return [(texts[r["image"]], ocr_text.grounded(r["answer"], texts[r["image"]])[0]) for r in rows if r["image"] in texts][:args.bills]


async def run(args: argparse.Namespace) -> None:
    settings = get_settings()
    saved = ProviderStore(settings.provider_store_file, settings.provider_store_key_file).get(1, "local")
    key = os.environ.get("HIS_MODEL_KEY") or (saved.key if saved else "")
    done: list[tuple[dict[str, Any], dict[str, Any]]] = []
    failed: list[str] = []
    began, gate = time.monotonic(), asyncio.Semaphore(args.together)
    async with httpx.AsyncClient(timeout=180) as http:
        async def one(number: int, text: str, want: dict[str, Any]) -> None:
            async with gate:
                try:
                    reply = await http.post(f"{args.local}/chat/completions", headers={"Authorization": f"Bearer {key}"}, json={
                        "model": args.model, "temperature": 0, "max_tokens": 3000, "response_format": {"type": "json_object"},
                        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "OCR text:\n" + text[:MAX_TEXT]}]})
                    reply.raise_for_status()
                    got = json.loads(reply.json()["choices"][0]["message"]["content"])
                    done.append((got if isinstance(got, dict) else {}, want))
                except (httpx.HTTPError, ValueError, KeyError) as error:
                    failed.append(f"bill {number}: {type(error).__name__}")
                    done.append(({}, want))  # an unusable answer is a wrong answer, not a skipped one
        await asyncio.gather(*(one(i, text, want) for i, (text, want) in enumerate(bills(args))))
    print(json.dumps({**score(done), "failed": failed, "seconds": round(time.monotonic() - began)}, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", required=True, help="the model address, e.g. http://localhost:11500/v1")
    parser.add_argument("--model", default="his-llama")
    parser.add_argument("--bills", type=int, default=20)
    parser.add_argument("--together", type=int, default=2)
    parser.add_argument("--ocr", type=Path, help="{image: text}: real OCR text of the drawn test bills")
    parser.add_argument("--src", type=Path, default=Path(".data/training/invoice-vision"))
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
