"""Voice: speech-to-text and text-to-speech through Sarvam, behind the delegated token. Synthetic text only."""

import base64
import json
import struct

import httpx
import pytest
from httpx import ASGITransport, AsyncClient
from pydantic import SecretStr

from app.core.settings import Settings
from app.main import create_app
from app.main import identity as signed_in
from app.orchestration.orchestrator import Orchestrator
from app.speech.sarvam import Sarvam
from tests.conftest import identity

KEY = "test-key-never-real"


def wav(seconds: float = 1.0, rate: int = 16_000, channels: int = 1) -> bytes:
    data = b"\x00\x00" * int(seconds * rate)
    header = b"RIFF" + struct.pack("<I", 36 + len(data)) + b"WAVEfmt " + struct.pack(
        "<IHHIIHH", 16, 1, channels, rate, rate * 2 * channels, 2 * channels, 16
    )
    return header + b"data" + struct.pack("<I", len(data)) + data


class FakeSarvam:
    """Records what is sent to the cloud service and answers like it."""

    def __init__(self, status: int = 200, transcript: str = "वेंडर की सूची दिखाओ", language: str = "hi-IN") -> None:
        self.requests: list[httpx.Request] = []
        self.status, self.transcript, self.language = status, transcript, language

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.status != 200:
            return httpx.Response(self.status, json={"error": {"message": f"secret {KEY}", "code": "x"}})
        if request.url.path == "/speech-to-text":
            return httpx.Response(200, json={"transcript": self.transcript, "language_code": self.language})
        chunks = [base64.b64encode(b"AAAA").decode(), base64.b64encode(b"BBBB").decode()]
        return httpx.Response(200, json={"audios": chunks})


def client_for(fake: FakeSarvam, engine: Orchestrator, key: str | None = KEY) -> AsyncClient:
    settings = Settings(_env_file=None, sarvam_api_key=SecretStr(key) if key else None)
    engine_speech = Sarvam(settings, transport=httpx.MockTransport(fake.handle)) if key else None
    app = create_app(settings, orchestrator=engine, speech=engine_speech)
    app.state.orchestrator = engine  # the lifespan is not run by this transport
    app.dependency_overrides[signed_in] = lambda: identity()
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://test")


async def test_status_says_what_voice_can_do(engine: Orchestrator) -> None:
    async with client_for(FakeSarvam(), engine) as client:
        assert (await client.get("/v1/speech")).json() == {"available": True, "hindi": True, "speak": True}
    async with client_for(FakeSarvam(), engine, key=None) as client:
        assert (await client.get("/v1/speech")).json() == {"available": False, "hindi": False, "speak": False}


async def test_transcribe_sends_the_clip_to_sarvam_and_returns_hindi_text(engine: Orchestrator) -> None:
    fake = FakeSarvam()
    async with client_for(fake, engine) as client:
        reply = await client.post("/v1/transcribe", content=wav(), headers={"Content-Type": "audio/wav"})
    assert reply.status_code == 200
    assert reply.json() == {"text": "वेंडर की सूची दिखाओ", "language": "hi-IN"}
    sent = fake.requests[0]
    assert sent.headers["api-subscription-key"] == KEY
    body = sent.read()
    assert b"saaras:v4" in body and b"codemix" in body and b'name="language_code"' in body and b"unknown" in body
    assert b"GSTIN" in body  # HIS vocabulary hint (keyterms)


async def test_transcribe_can_be_told_the_language(engine: Orchestrator) -> None:
    fake = FakeSarvam()
    async with client_for(fake, engine) as client:
        await client.post("/v1/transcribe?language=hi", content=wav(), headers={"Content-Type": "audio/wav"})
    assert b"hi-IN" in fake.requests[0].read()


@pytest.mark.parametrize(
    ("clip", "status"),
    [(b"not a wav file at all, but long enough to pass the size check....", 415), (wav(0.1), 400), (wav(30), 413),
     (wav(rate=8000), 400), (wav(channels=2), 400)],
)
async def test_transcribe_rejects_bad_audio_before_calling_the_cloud(
    engine: Orchestrator, clip: bytes, status: int
) -> None:
    fake = FakeSarvam()
    async with client_for(fake, engine) as client:
        reply = await client.post("/v1/transcribe", content=clip, headers={"Content-Type": "audio/wav"})
    assert reply.status_code == status
    assert fake.requests == []


async def test_transcribe_without_a_key_is_unavailable(engine: Orchestrator) -> None:
    async with client_for(FakeSarvam(), engine, key=None) as client:
        reply = await client.post("/v1/transcribe", content=wav(), headers={"Content-Type": "audio/wav"})
    assert reply.status_code == 503 and reply.json()["code"] == "SPEECH_UNAVAILABLE"


@pytest.mark.parametrize(("upstream", "code"), [(402, "SPEECH_UNAVAILABLE"), (429, "SPEECH_BUSY"), (500, "SPEECH_UNAVAILABLE")])
async def test_cloud_failures_become_503_without_leaking_the_key(engine: Orchestrator, upstream: int, code: str) -> None:
    async with client_for(FakeSarvam(status=upstream), engine) as client:
        reply = await client.post("/v1/transcribe", content=wav(), headers={"Content-Type": "audio/wav"})
    assert reply.status_code == 503 and reply.json()["code"] == code
    assert KEY not in reply.text


async def test_silence_gives_empty_text(engine: Orchestrator) -> None:
    async with client_for(FakeSarvam(transcript="  "), engine) as client:
        reply = await client.post("/v1/transcribe", content=wav(), headers={"Content-Type": "audio/wav"})
    assert reply.json()["text"] == ""


async def test_speak_reads_hindi_with_a_hindi_voice_and_joins_the_audio(engine: Orchestrator) -> None:
    fake = FakeSarvam()
    async with client_for(fake, engine) as client:
        reply = await client.post("/v1/speak", json={"text": "तेरह वेंडर मिले हैं।"})
    assert reply.status_code == 200 and reply.headers["content-type"] == "audio/wav"
    assert reply.content == b"AAAABBBB"
    sent = json.loads(fake.requests[0].read())
    assert sent["target_language_code"] == "hi-IN" and sent["model"] == "bulbul:v3" and sent["speaker"]


async def test_speak_reads_english_and_hinglish(engine: Orchestrator) -> None:
    fake = FakeSarvam()
    async with client_for(fake, engine) as client:
        await client.post("/v1/speak", json={"text": "13 vendors found."})
        await client.post("/v1/speak", json={"text": "Vendor ka naam batao.", "language": "hinglish"})
    first, second = (json.loads(r.read())["target_language_code"] for r in fake.requests)
    assert (first, second) == ("en-IN", "hi-IN")


async def test_speak_refuses_text_with_identifiers_and_never_sends_it(engine: Orchestrator) -> None:
    fake = FakeSarvam()
    async with client_for(fake, engine) as client:
        reply = await client.post("/v1/speak", json={"text": "Phone 9829012345 par call karein."})
    assert reply.status_code == 409 and reply.json()["code"] == "HAS_IDENTIFIERS"
    assert fake.requests == []


async def test_speak_limits_the_text(engine: Orchestrator) -> None:
    async with client_for(FakeSarvam(), engine) as client:
        assert (await client.post("/v1/speak", json={"text": "a" * 1201})).status_code == 422
        assert (await client.post("/v1/speak", json={"text": " "})).status_code == 422


async def test_voice_use_is_audited_without_the_words(engine: Orchestrator) -> None:
    async with client_for(FakeSarvam(), engine) as client:
        await client.post("/v1/transcribe", content=wav(), headers={"Content-Type": "audio/wav"})
        await client.post("/v1/speak", json={"text": "वेंडर की सूची"})
    rows = await engine.audit.overview(1)
    text = json.dumps(rows, ensure_ascii=False)
    assert "वेंडर" not in text


async def test_voice_needs_a_delegated_token(engine: Orchestrator) -> None:
    settings = Settings(_env_file=None, sarvam_api_key=SecretStr(KEY))
    app = create_app(settings, orchestrator=engine, speech=Sarvam(settings))
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        assert (await client.get("/v1/speech")).status_code == 401
        assert (await client.post("/v1/transcribe", content=wav())).status_code == 401
        assert (await client.post("/v1/speak", json={"text": "hi"})).status_code == 401


async def test_hindi_message_asks_the_model_for_hindi(engine: Orchestrator, script, his) -> None:  # type: ignore[no-untyped-def]
    from app.orchestration.orchestrator import Request

    script.steps = ["वेंडर कई हैं।"]
    await engine.handle(identity(), Request("वेंडर की सूची दिखाओ", "", "", "vendor-master", 0, [], []), lambda _s: None)
    assert "reply in Hindi" in script.seen[0]
