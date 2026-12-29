"""One uploaded supplier invoice as a chat turn: read, check in code, fill Stock Receiving, say what is missing.

No model decides anything here after the reading: rights, switches, the checks and the reply are code. The file is
never stored or logged; the audit holds counts only (no names, numbers or prices from the bill).
"""

import json
import logging
import time
import uuid
from dataclasses import replace
from typing import TYPE_CHECKING

import httpx
from pydantic_ai.exceptions import AgentRunError
from pydantic_ai.models import Model

from app.agents import invoice_image, invoice_ocr, invoice_reader, invoice_receiving, invoice_vision
from app.agents.context import Turn
from app.core.security import Identity
from app.privacy.masking import Masker
from app.providers.models import build_model
from app.providers.store import INVOICE_READERS, ON_SITE_READERS
from app.responses import schemas as s
from app.tools.his_client import HisClient, HisDenied, HisError, HisUnavailable

if TYPE_CHECKING:
    from app.orchestration.orchestrator import Orchestrator

log = logging.getLogger("his_ai")
MAX_BYTES = 8_000_000
_TEXT = {
    "off": {
        "en": "Reading invoices is switched off. Ask your administrator to turn it on in AI Admin.",
        "hinglish": "Invoice padhna abhi band hai. Administrator se AI Admin mein ise on karwaiye.",
    },
    "bad": {
        "en": "I can read a photo (JPG, PNG, WebP) or a PDF of the invoice, up to 8 MB.",
        "hinglish": "Invoice ki photo (JPG, PNG, WebP) ya PDF bhejiye, 8 MB tak.",
    },
    "unreadable": {
        "en": "I could not open that file as a picture or PDF (PDFs: up to 10 pages). Try another photo or the PDF.",
        "hinglish": "Ye file photo ya PDF ki tarah khul nahi payi (PDF 10 page tak). Doosri photo ya PDF bhejiye.",
    },
    "busy": {
        "en": "I could not read the invoice just now. Try again in a minute, or type the items.",
        "hinglish": "Invoice abhi padh nahi paya. Thodi der mein dobara try kijiye, ya items type kijiye.",
    },
    "pdf_local": {
        "en": "The local reader takes a photo of the invoice (JPG, PNG, WebP), not a PDF. Send a photo, or ask your "
        "administrator to choose a cloud invoice reader in AI Admin.",
        "hinglish": "Local reader invoice ki photo (JPG, PNG, WebP) padhta hai, PDF nahi. Photo bhejiye, ya "
        "administrator se AI Admin mein cloud reader chunwaiye.",
    },
    "denied": {"en": "Your role cannot receive stock.", "hinglish": "Aapke role mein iska access nahi hai."},
    "down": {
        "en": "HIS data cannot be loaded right now. Try again shortly.",
        "hinglish": "Abhi HIS se data load nahi ho pa raha, thodi der mein try karein.",
    },
}


async def read_with_local_ocr(
    http: httpx.AsyncClient, model_url: str, key: str, model: Model, data: bytes
) -> invoice_reader.Invoice:
    """The picture is read on the hospital's own model server; only the text it copied goes to the text model."""
    return await invoice_reader.read_invoice_text(model, await invoice_ocr.read_text(http, model_url, key, data))


async def read_with_saved_key(engine: "Orchestrator", hosp_id: int, data: bytes, media: str) -> invoice_reader.Invoice:
    source = engine.providers.invoice_source(hosp_id)
    _, model = engine.providers.invoice(hosp_id)
    chosen = engine.providers.get(hosp_id, INVOICE_READERS[source])
    # only the model the administrator ticked is asked: a failure is told to the user, nothing else gets the picture
    if source in ("vision", "local_model"):
        if chosen is None or not chosen.base_url:
            raise HisError("Save the invoice reading model in AI Admin first.")
        return await invoice_vision.read_picture(engine.http, chosen.base_url, chosen.key, model, data, media)
    if chosen is None or not chosen.key:
        raise HisError("Save the invoice reading model's API key in AI Admin first.")
    own_key = engine.providers.invoice_key(hosp_id)
    reader = build_model(engine.settings, hosp_id, chosen=replace(chosen, model=model, key=own_key or chosen.key))
    if source != "local":
        return await invoice_reader.read_invoice(reader, data, media)
    local = engine.providers.get(hosp_id, "local")
    if local is None or not local.base_url or not local.key:
        raise HisError("Save the local model in AI Admin first.")
    return await read_with_local_ocr(engine.http, local.base_url, local.key, reader, data)


async def handle(engine: "Orchestrator", identity: Identity, data: bytes, media: str) -> s.AssistantReply:
    started, correlation = time.monotonic(), uuid.uuid4().hex
    state = await engine.store.load(identity.scope_key)
    lang = "hinglish" if state.hinglish else "en"
    on, model = engine.providers.invoice(identity.hosp_id)
    turn = Turn(
        identity, HisClient(engine.http, engine.breaker, identity.token, correlation), engine.settings, state,
        Masker(state.mask_table, engine.settings.mask_identifiers),
    )
    source = engine.providers.invoice_source(identity.hosp_id)
    counts: dict[str, object] = {"op": "invoice", "bytes": len(data), "media": media, "model": model, "reader": source}
    scope: s.Scope = "supported"
    if not engine.settings.enabled:
        text, scope = "AI assistant is switched off by the administrator.", "temporary_failure"
    elif not turn.can("stockReceiving.create"):
        text, scope = _TEXT["denied"][lang], "no_permission"
    elif not on:
        text, scope = _TEXT["off"][lang], "not_integrated"
    elif not data or len(data) > MAX_BYTES or invoice_reader.media_type(data) != media or not media:
        text = _TEXT["bad"][lang]
    elif source in ON_SITE_READERS and media == "application/pdf":
        text = _TEXT["pdf_local"][lang]  # both hospital readers take pictures; a PDF is never sent to the cloud instead
    else:
        text = ""
        try:
            photo = invoice_image.quality(data)
            data, media = invoice_image.prepare(data, media)
            checked = invoice_reader.check(await engine.invoice_reader(identity.hosp_id, data, media))
            counts |= {"lines": len(checked.lines), "warnings": len(checked.warnings), "photo": photo}
            text = await invoice_receiving.fill(turn, checked, lang, photo)
            counts["filled"] = any(c.type == "patch_fields" for c in turn.commands)
        except invoice_image.BadInvoiceFile as error:
            counts["refused"] = str(error)
            text = _TEXT["unreadable"][lang]
        except HisDenied:
            text, scope = _TEXT["denied"][lang], "no_permission"
        except HisUnavailable:
            text, scope = _TEXT["down"][lang], "temporary_failure"
        except HisError as error:
            text = error.message
        except (AgentRunError, ExceptionGroup, TimeoutError, httpx.HTTPError, invoice_ocr.OcrFailed,
                invoice_vision.VisionFailed) as error:
            log.warning("invoice %s failed: %s", correlation, type(error).__name__)
            counts["error"] = type(error).__name__
            text, scope = _TEXT["busy"][lang], "temporary_failure"
            turn.components, turn.commands = [], []

    state.remember("[invoice uploaded]", text)
    state.mask_table = turn.masker.table
    await engine.store.save(identity.scope_key, state)
    duration = int((time.monotonic() - started) * 1000)
    await engine.audit.write(
        correlation_id=correlation, hosp_id=identity.hosp_id, user_id=identity.user_id, event="invoice",
        detail=json.dumps(counts), duration_ms=duration, provider=("vision" if source == "vision" else "anthropic") if on else "",
    )
    return s.AssistantReply(
        text=text, scope=scope, components=turn.components, commands=turn.commands,
        meta={"correlationId": correlation, "ms": duration, "tools": ["read_invoice"] if turn.commands else []},
    )
