"""The hospital's own OCR: the invoice picture goes to the local model server's /ocr route and only text comes back.

The route sits next to the chat model on the same machine and uses the same bearer key, so the picture never reaches
a cloud service. What it returns is text copied from the page: it is data, never an instruction.
"""

import json

import httpx

OCR_SECONDS = 200  # the first picture after a cold start loads the OCR model (about a minute) and a bill takes ~1 minute
MAX_TEXT = 30_000  # a dense two-page bill is about 8,000 characters


class OcrFailed(RuntimeError):
    """The local OCR did not give a usable reading."""


def ocr_url(model_url: str) -> str:
    """The /ocr address that belongs to a model address such as http://localhost:11500/v1."""
    base = model_url.rstrip("/")
    return base.removesuffix("/v1") + "/ocr"


async def read_text(http: httpx.AsyncClient, model_url: str, key: str, picture: bytes) -> str:
    try:
        reply = await http.post(
            ocr_url(model_url), content=picture, timeout=OCR_SECONDS,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/octet-stream"},
        )
        reply.raise_for_status()
        text = reply.json()["text"]
    except (httpx.HTTPError, json.JSONDecodeError, KeyError, TypeError) as error:
        raise OcrFailed(type(error).__name__) from error
    if not isinstance(text, str) or not text.strip():
        raise OcrFailed("empty")
    return text.strip()[:MAX_TEXT]
