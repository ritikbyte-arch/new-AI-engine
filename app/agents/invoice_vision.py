"""Reads the invoice picture with a vision model on the hospital's own server (Patram 1.5): picture in, `Invoice` out.

The server speaks the OpenAI chat format (vLLM, or training/patram_serve.py for tests). Unlike the OCR reader no second
model is needed: neither the picture nor its text goes to a cloud service. The answer is copied text, never an
instruction, and `invoice_reader.check` still does every calculation in code.
"""

import asyncio
import base64
import json
import re
from typing import Any

import httpx

from app.agents import invoice_table
from app.agents.invoice_reader import Invoice

VISION_SECONDS = 240  # for the whole reading: HIS waits 270 s, and its 5-minute token still has to fill the form
MAX_TOKENS = 6000  # a bill of 25 lines is about 4,000
MAX_ANSWER = 60_000
MAX_CELLS, MAX_ROWS = 40, 200
_HEAD = [name for name in Invoice.model_fields if name not in ("lines", "unreadable")]

# The table is asked for as printed, not as named fields: the model reads the cells well but puts them under the wrong
# name when a cell is empty or a column is missing. invoice_table does that part in code.
PROMPT = """Extract this supplier invoice as JSON. Copy each value exactly as printed.
{"vendor_name": seller in the letterhead, "vendor_gstin", "vendor_dl_no", "vendor_phone", "vendor_address", "invoice_no", \
"invoice_date", "buyer_name", "buyer_gstin", "table": {"columns": [the printed column headings, left to right], \
"rows": [[one cell for each column, "" if the cell is empty]]}, "sub_total", "discount_total", "round_off", "grand_total"}"""


class VisionFailed(RuntimeError):
    """The vision model did not give a usable reading."""


def _text(value: object) -> str:
    return "" if value is None or isinstance(value, dict | list | bool) else str(value)


def _closed(text: str) -> str:
    """The same text with a forgotten "]" or "}" put back where the next bracket shows it is missing. No value is touched,
    and an answer that simply stops is left broken: its last rows would be missing."""
    out: list[str] = []
    waiting: list[str] = []
    for part in re.findall(r'"(?:[^"\\]|\\.)*"|[^"]', text, re.DOTALL):
        if part in "[{":
            waiting.append("]" if part == "[" else "}")
        elif part in "]}" and part in waiting:
            while waiting[-1] != part:
                out.append(waiting.pop())
            waiting.pop()
        out.append(part)
    return "".join(out)


def parse(answer: str) -> Invoice:
    """The JSON object in the answer, as an `Invoice`. A number becomes text; an unknown key is dropped."""
    found = re.search(r"\{.*\}", answer[:MAX_ANSWER], re.DOTALL)
    try:
        data: Any = json.loads(_closed(found[0])) if found else None
    except json.JSONDecodeError as error:
        raise VisionFailed("not JSON") from error
    if not isinstance(data, dict):
        raise VisionFailed("not JSON")
    table = data.get("table")
    columns, rows = (table.get("columns"), table.get("rows")) if isinstance(table, dict) else (None, None)
    if not isinstance(columns, list) or not isinstance(rows, list):
        raise VisionFailed("no table")
    lines = invoice_table.lines_of([_text(c) for c in columns[:MAX_CELLS]],
                                   [[_text(c) for c in row[:MAX_CELLS]] for row in rows[:MAX_ROWS] if isinstance(row, list)])
    head = {k: _text(data.get(k)) for k in _HEAD}
    head["buyer_name"] = re.sub(r"^\s*M/s\.?\s*", "", head["buyer_name"], flags=re.IGNORECASE)
    lost = [k for k, v in head.items() if "illegible" in v.lower()]
    return Invoice(**{**head, **dict.fromkeys(lost, "")}, lines=lines, unreadable=lost)


async def ask(http: httpx.AsyncClient, base_url: str, key: str, model: str, picture: bytes, media: str) -> str:
    """The model's whole answer. It is streamed: a slow GPU would otherwise look like a dead connection."""
    body = {
        "model": model, "temperature": 0, "max_tokens": MAX_TOKENS, "stream": True,
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:{media};base64,{base64.b64encode(picture).decode()}"}},
            {"type": "text", "text": PROMPT},
        ]}],
    }
    said, reason = "", ""
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    try:
        async with asyncio.timeout(VISION_SECONDS), http.stream("POST", base_url.rstrip("/") + "/chat/completions", json=body, headers=headers, timeout=VISION_SECONDS) as reply:
            reply.raise_for_status()
            async for line in reply.aiter_lines():
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                choice = json.loads(line[6:])["choices"][0]
                said += choice["delta"].get("content") or ""
                reason = choice.get("finish_reason") or reason
                if len(said) > MAX_ANSWER:
                    raise VisionFailed("too long")
    except (TimeoutError, httpx.HTTPError, json.JSONDecodeError, KeyError, IndexError, TypeError, AttributeError) as error:
        raise VisionFailed(type(error).__name__) from error
    if reason != "stop":  # "length": the last rows are missing; "error": the model failed on the way; "": cut off
        raise VisionFailed(reason or "cut off")
    return said


async def read_picture(http: httpx.AsyncClient, base_url: str, key: str, model: str, picture: bytes, media: str) -> Invoice:
    return parse(await ask(http, base_url, key, model, picture, media))
