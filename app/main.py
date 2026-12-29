"""FastAPI entry point. Only HIS calls this server."""

import asyncio
import json
import logging
import secrets
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import UTC, datetime
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field, SecretStr, StringConstraints

from app.agents.invoice_reader import media_type
from app.core import telemetry
from app.core.security import Identity, InvalidToken, verify_token
from app.core.settings import Settings, get_settings
from app.forms.module import modules
from app.orchestration.invoice_turn import MAX_BYTES as MAX_INVOICE_BYTES
from app.orchestration.orchestrator import Orchestrator
from app.orchestration.orchestrator import Request as TurnRequest
from app.orchestration.state import MemoryStore, RedisStore, Store, redis_client
from app.persistence.audit import Audit
from app.privacy.masking import Masker
from app.providers.check import check_reader, test_provider
from app.providers.models import approved
from app.providers.store import INVOICE_READERS, BadProvider, ProviderStore
from app.speech.sarvam import (
    MAX_AUDIO_BYTES,
    MAX_SPEAK_CHARS,
    InvalidAudio,
    Sarvam,
    SpeechError,
    wav_seconds,
)
from app.tools.his_client import build_http


class Screen(BaseModel):
    errors: list[str] = Field(default_factory=list, max_length=12)
    route: str = Field(default="", max_length=128)
    record_id: int = Field(default=0, alias="recordId", ge=0)


class Ack(BaseModel):
    command_id: str = Field(alias="commandId", max_length=64)
    ok: bool


class ChatBody(BaseModel):
    message: str = Field(default="", max_length=2000)
    action: str = Field(default="", max_length=40)
    value: str = Field(default="", max_length=256)
    screen: Screen = Field(default_factory=Screen)
    acks: list[Ack] = Field(default_factory=list, max_length=20)


def invoice_setting(saved: ProviderStore, hosp_id: int) -> dict[str, object]:
    on, model = saved.invoice(hosp_id)
    result: dict[str, object] = {"on": on, "model": model, "source": saved.invoice_source(hosp_id)}
    if saved.invoice_separate(hosp_id):
        key = saved.invoice_key(hosp_id)
        result |= {"separate": True, "keyHint": key[-4:] if len(key) >= 12 else ""}
    return result


class FeedbackBody(BaseModel):
    rating: Literal["up", "down"]
    question: str = Field(default="", max_length=300)
    note: str = Field(default="", max_length=300)


class ProviderBody(BaseModel):
    action: Literal["list", "save", "use", "test", "remove", "limits", "invoice", "testInvoice"]
    provider: Literal["", "anthropic", "openai", "groq", "nvidia", "gemini", "local", "vision"] = ""
    model: str = Field(default="", max_length=120)
    base_url: str = Field(default="", alias="baseUrl", max_length=200)
    api_key: SecretStr = Field(default=SecretStr(""), alias="apiKey", max_length=400)
    invoice_on: bool = Field(default=False, alias="invoiceOn")
    invoice_separate: bool = Field(default=False, alias="invoiceSeparate")
    invoice_source: Literal["claude", "openai", "gemini", "local", "local_model", "vision"] = Field(
        default="claude", alias="invoiceSource"
    )
    user_daily_tokens: int = Field(default=0, alias="userDailyTokens")
    tenant_daily_tokens: int = Field(default=0, alias="tenantDailyTokens")


class SpeakBody(BaseModel):
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_SPEAK_CHARS)]
    language: Literal["auto", "en", "hinglish", "hi"] = "auto"


class SyncBody(BaseModel):
    draft_id: str = Field(alias="draftId", max_length=64)
    base_version: int = Field(alias="baseVersion")
    values: dict[str, str] = Field(max_length=20)
    labels: dict[str, str] = Field(default_factory=dict, max_length=20)


def identity(request: Request, authorization: Annotated[str, Header()] = "") -> Identity:
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not token:
        raise HTTPException(401, "Delegated token required")
    try:
        return verify_token(token, request.app.state.settings)
    except InvalidToken:
        raise HTTPException(401, "Invalid or expired delegated token") from None


Who = Annotated[Identity, Depends(identity)]


def create_app(
    settings: Settings | None = None, orchestrator: Orchestrator | None = None, speech: Sarvam | None = None
) -> FastAPI:
    settings = settings or get_settings()
    key = settings.sarvam_api_key
    voice = speech or (Sarvam(settings) if key is not None and key.get_secret_value() else None)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if orchestrator is not None:
            app.state.orchestrator = orchestrator
            yield
            return
        store: Store = MemoryStore()
        if settings.redis_url:
            store = RedisStore(redis_client(settings.redis_url), settings.state_ttl_seconds)
        audit = Audit(settings.database_url, settings.audit_retention_days)
        await audit.start()
        http = build_http(settings)
        monitoring = telemetry.build(settings)
        app.state.orchestrator = Orchestrator(settings, store, audit, http, telemetry=monitoring)
        yield
        monitoring.close()  # sends what is still queued
        await http.aclose()

    app = FastAPI(title="HIS AI server", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.settings = settings

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, exc: RequestValidationError) -> JSONResponse:
        # the default answer repeats what was sent, which here can be an API key
        return JSONResponse({"detail": "Invalid request"}, status_code=422)

    @app.get("/health")
    async def health() -> dict[str, object]:
        return {"status": "ok", "enabled": settings.enabled, "providers": approved(settings, 0)}

    @app.post("/v1/chat")
    async def chat(body: ChatBody, who: Who, request: Request) -> StreamingResponse:
        if not body.message.strip() and not body.action:
            raise HTTPException(422, "message or action is required")
        turn = TurnRequest(
            body.message,
            body.action,
            body.value,
            body.screen.route,
            body.screen.record_id,
            [(a.command_id, a.ok) for a in body.acks],
            body.screen.errors,
        )

        async def events() -> AsyncIterator[str]:
            queue: asyncio.Queue[str] = asyncio.Queue()
            task = asyncio.create_task(request.app.state.orchestrator.handle(who, turn, queue.put_nowait))
            yield 'event: status\ndata: {"step": "thinking"}\n\n'
            while not task.done() or not queue.empty():
                try:
                    step = await asyncio.wait_for(queue.get(), 0.1)
                    yield f"event: status\ndata: {json.dumps({'step': step})}\n\n"
                except TimeoutError:
                    continue
            try:
                reply = await task
            except Exception:  # the stream must always end with something readable
                logging.getLogger("his_ai").exception("turn failed")
                yield 'event: error\ndata: {"message": "AI abhi busy hai, dobara try karein."}\n\n'
                return
            # the guard has validated the text first, so unchecked words are never shown
            words = reply.text.split(" ")
            for start in range(0, len(words), 3):
                chunk = " ".join(words[start : start + 3]) + (" " if start + 3 < len(words) else "")
                yield f"event: delta\ndata: {json.dumps({'text': chunk}, ensure_ascii=False)}\n\n"
            yield f"event: final\ndata: {reply.model_dump_json(by_alias=True)}\n\n"

        return StreamingResponse(
            events(), media_type="text/event-stream", headers={"Cache-Control": "no-store"}
        )

    def voice_error(status: int, code: str) -> JSONResponse:
        return JSONResponse({"code": code}, status_code=status, headers={"Cache-Control": "no-store"})

    async def voice_audit(request: Request, who: Identity, detail: dict[str, object]) -> None:
        # counts only: never the audio, the words or the identifiers
        engine: Orchestrator = request.app.state.orchestrator
        await engine.audit.write(
            correlation_id=uuid.uuid4().hex,
            hosp_id=who.hosp_id,
            user_id=who.user_id,
            event="voice",
            detail=json.dumps(detail | {"engine": "sarvam"}),
        )

    @app.get("/v1/speech")
    async def speech_status(who: Who) -> dict[str, bool]:
        """What voice can do here, so the browser shows the microphone only when it can work."""
        on = voice is not None
        return {"available": on, "hindi": on, "speak": on}

    @app.post("/v1/transcribe", response_model=None)
    async def transcribe(
        who: Who, request: Request, language: Literal["auto", "hi", "en"] = "auto"
    ) -> JSONResponse | dict[str, str]:
        """One spoken turn (16 kHz mono 16-bit WAV, up to 15 s) to text."""
        if voice is None:
            return voice_error(503, "SPEECH_UNAVAILABLE")
        audio = bytearray()
        async for part in request.stream():
            audio += part
            if len(audio) > MAX_AUDIO_BYTES:
                return voice_error(413, "REQUEST_TOO_LARGE")
        try:
            seconds = wav_seconds(bytes(audio))
        except InvalidAudio as bad:
            return voice_error(bad.status, bad.code)
        try:
            text, spoken = await voice.transcribe(bytes(audio), language)
        except SpeechError as failed:
            return voice_error(503, failed.code)
        await voice_audit(request, who, {"op": "transcribe", "seconds": round(seconds, 1), "language": spoken})
        return {"text": text, "language": spoken}

    @app.post("/v1/invoice", response_model=None)
    async def invoice(who: Who, request: Request) -> Response | JSONResponse:
        """One supplier invoice (photo or PDF, up to 8 MB) read and put on the Stock Receiving screen. Never saved."""
        data = bytearray()
        async for part in request.stream():
            data += part
            if len(data) > MAX_INVOICE_BYTES:
                return voice_error(413, "REQUEST_TOO_LARGE")
        engine: Orchestrator = request.app.state.orchestrator
        reply = await engine.handle_invoice(who, bytes(data), media_type(bytes(data)))
        return Response(reply.model_dump_json(by_alias=True), media_type="application/json",
                        headers={"Cache-Control": "no-store"})

    @app.post("/v1/speak", response_model=None)
    async def speak(body: SpeakBody, who: Who, request: Request) -> Response | JSONResponse:
        """A reply as speech. Text that holds patient identifiers is refused: the browser reads it with its own voice."""
        if voice is None:
            return voice_error(503, "SPEECH_UNAVAILABLE")
        if Masker({}, True).mask(body.text) != body.text:
            return voice_error(409, "HAS_IDENTIFIERS")
        hindi = body.language in ("hi", "hinglish") or any("\u0900" <= c <= "\u097f" for c in body.text)
        try:
            clip = await voice.speak(body.text, "hi-IN" if hindi else "en-IN")
        except SpeechError as failed:
            return voice_error(503, failed.code)
        await voice_audit(request, who, {"op": "speak", "chars": len(body.text)})
        return Response(clip, media_type="audio/wav", headers={"Cache-Control": "no-store"})

    @app.post("/v1/draft-sync")
    async def draft_sync(body: SyncBody, who: Who, request: Request) -> dict[str, object]:
        """The user's own typing on the screen flows back into the draft."""
        engine: Orchestrator = request.app.state.orchestrator
        async with engine.locks.hold(who.scope_key):
            state = await engine.store.load(who.scope_key)
            draft = state.draft
            if not draft or draft.draft_id != body.draft_id or body.base_version != draft.version:
                return {"accepted": False, "version": draft.version if draft else 0}
            for key, value in body.values.items():
                if value:
                    draft.put(key, value[:500], body.labels.get(key, value)[:500])
                else:
                    draft.values.pop(key, None)
                    draft.labels.pop(key, None)
            draft.version += 1
            await engine.store.save(who.scope_key, state)
            return {"accepted": True, "version": draft.version}

    @app.post("/v1/feedback")
    async def feedback(body: FeedbackBody, who: Who, request: Request) -> dict[str, bool]:
        engine: Orchestrator = request.app.state.orchestrator
        masker = Masker({}, True)
        detail = {
            "rating": body.rating,
            "question": masker.mask(body.question),
            "note": masker.mask(body.note),
        }
        await engine.audit.write(
            correlation_id=uuid.uuid4().hex,
            hosp_id=who.hosp_id,
            user_id=who.user_id,
            event="feedback",
            detail=json.dumps(detail, ensure_ascii=False),
        )
        return {"ok": True}

    @app.get("/v1/admin/overview")
    async def overview(who: Who, request: Request) -> dict[str, object]:
        if "ai.admin" not in who.capabilities:
            raise HTTPException(403, "Administrator access required")
        engine: Orchestrator = request.app.state.orchestrator
        return {
            **await engine.audit.overview(who.hosp_id),
            "enabled": settings.enabled,
            "providers": [f"{chosen.provider} · {chosen.model}"]
            if (chosen := engine.providers.active(who.hosp_id))
            else approved(settings, who.hosp_id),
            "modules": [{"key": m.key, "title": m.screen_title} for m in modules().values()],
            "invoice": invoice_setting(engine.providers, who.hosp_id),
        }

    @app.post("/v1/admin/providers")
    async def providers(body: ProviderBody, who: Who, request: Request) -> dict[str, object]:
        if "ai.admin" not in who.capabilities:
            raise HTTPException(403, "Administrator access required")
        engine: Orchestrator = request.app.state.orchestrator
        saved, hosp = engine.providers, who.hosp_id
        if body.action in ("save", "test", "remove") and not body.provider:
            raise HTTPException(400, "Choose a provider.")
        result: dict[str, object] = {}
        try:
            if body.action == "limits":
                saved.set_limits(hosp, body.user_daily_tokens, body.tenant_daily_tokens)
            elif body.action == "save":
                saved.save(hosp, body.provider, body.model, body.api_key.get_secret_value(), body.base_url)
            elif body.action == "use":
                saved.use(hosp, body.provider)
            elif body.action == "invoice":
                saved.set_invoice(
                    hosp, body.invoice_on, body.model, body.invoice_source,
                    body.api_key.get_secret_value(), body.invoice_separate,
                )
            elif body.action == "testInvoice":
                reader = saved.get(hosp, INVOICE_READERS[saved.invoice_source(hosp)])
                if reader is None or saved.invoice_source(hosp) in ("vision", "local_model"):
                    raise BadProvider("Save the invoice settings of a cloud reader first.")
                reader = replace(reader, model=saved.invoice(hosp)[1], key=saved.invoice_key(hosp) or reader.key)
                result["test"] = await test_provider(engine.settings, hosp, reader)
            elif body.action == "remove":
                saved.remove(hosp, body.provider)
            elif body.action == "test":
                chosen = saved.get(hosp, body.provider)
                if chosen is None:
                    raise BadProvider("Save this provider first.")
                if chosen.provider == "vision":
                    result["test"] = await check_reader(engine.http, chosen)
                else:
                    result["test"] = await test_provider(engine.settings, hosp, chosen)
        except BadProvider as exc:
            raise HTTPException(400, str(exc)) from None
        if body.action != "list":
            await engine.audit.write(
                correlation_id=uuid.uuid4().hex,
                hosp_id=hosp,
                user_id=who.user_id,
                event="provider",
                detail=json.dumps(
                    {"action": body.action, "provider": body.provider, "model": body.model}
                    | ({"limits": engine.limits(hosp)} if body.action == "limits" else {})
                ),
            )
        user_limit, tenant_limit = engine.limits(hosp)
        today = f"{datetime.now(UTC).date().isoformat()}:{hosp}"  # the same key the orchestrator counts in
        used = await engine.store.add_usage(today, 0)
        limits = {"user": user_limit, "tenant": tenant_limit, "usedToday": used}
        return {**result, "providers": saved.listing(hosp), "limits": limits, "invoice": invoice_setting(saved, hosp)}

    @app.get("/v1/admin/usage")
    async def usage(
        request: Request, hosp_id: int, x_admin_key: Annotated[str, Header()] = ""
    ) -> list[dict[str, object]]:
        key = settings.admin_key
        if not key or not secrets.compare_digest(x_admin_key, key.get_secret_value()):
            raise HTTPException(403, "Admin key required")
        engine: Orchestrator = request.app.state.orchestrator
        return await engine.audit.usage(hosp_id)

    return app


app = create_app()
