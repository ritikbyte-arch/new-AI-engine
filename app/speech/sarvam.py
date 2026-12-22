"""Speech for the voice assistant through Sarvam AI (owner decision 2026-12-21: Sarvam for now, replacing local Whisper).

Speech-to-text uses `saaras:v4` in code-mix mode: Hindi comes back in Devanagari with English words (vendor names,
GSTIN) in Latin letters, and the language is detected from the audio, so Hindi, Hinglish and English need no switch.
Text-to-speech uses Bulbul with an Indian voice. The key lives only in this server's environment; the browser and HIS
never see it. Audio and reply text leave the hospital network for Sarvam, so callers must not send text that holds
patient identifiers (see `app.main`): those replies are read by the browser's own offline voice instead.
"""

import base64
import json
import struct

import httpx

from app.core.settings import Settings

SAMPLE_RATE = 16_000
MIN_AUDIO_SECONDS = 0.3
# One spoken turn. Sarvam's REST speech-to-text takes under 30 s. The browser ends a turn at 28 s and starts the next
# one if the user keeps talking.
MAX_AUDIO_SECONDS = 29
MAX_AUDIO_BYTES = MAX_AUDIO_SECONDS * SAMPLE_RATE * 2 + 4096
MAX_SPEAK_CHARS = 1200
TIMEOUT_S = 25.0

# Words Whisper-like models spell wrongly without a hint (saaras:v4 takes up to 50 key terms of 64 characters).
HIS_KEYTERMS = [
    "HIS", "GSTIN", "GRN", "OPD", "IPD", "UHID", "vendor", "vendor master", "manufacturer", "rack", "purchase order",
    "purchase request", "stock receiving", "admission", "discharge", "billing", "invoice", "challan", "pincode",
    "drug licence", "credit days", "approval", "patient registration",
]

_LANGUAGES = {"auto": "unknown", "hi": "hi-IN", "en": "en-IN"}


class SpeechError(Exception):
    """Base for failures the API turns into a 503."""

    code = "SPEECH_UNAVAILABLE"


class SpeechBusy(SpeechError):
    code = "SPEECH_BUSY"


class InvalidAudio(Exception):
    def __init__(self, status: int, code: str) -> None:
        super().__init__(code)
        self.status, self.code = status, code


def wav_seconds(data: bytes) -> float:
    """Length of a 16 kHz mono 16-bit PCM WAV; InvalidAudio for anything else."""
    if len(data) > MAX_AUDIO_BYTES:
        raise InvalidAudio(413, "REQUEST_TOO_LARGE")
    if len(data) < 44 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise InvalidAudio(415, "AUDIO_WAV_REQUIRED")
    offset, fmt, samples = 12, None, None
    while offset + 8 <= len(data):
        chunk, size = data[offset : offset + 4], int(struct.unpack_from("<I", data, offset + 4)[0])
        start = offset + 8
        if chunk == b"fmt " and size >= 16:
            fmt = struct.unpack_from("<HHIIHH", data, start)
        elif chunk == b"data":
            samples = min(size, len(data) - start)
            break
        offset = start + size + (size & 1)
    if fmt is None or samples is None:
        raise InvalidAudio(400, "INVALID_AUDIO")
    audio_format, channels, rate, _, _, bits = fmt
    if (audio_format, channels, rate, bits) != (1, 1, SAMPLE_RATE, 16):
        raise InvalidAudio(400, "INVALID_AUDIO")
    seconds = samples / (SAMPLE_RATE * 2)
    if seconds < MIN_AUDIO_SECONDS:
        raise InvalidAudio(400, "INVALID_AUDIO")
    return seconds


class Sarvam:
    def __init__(self, settings: Settings, transport: httpx.AsyncBaseTransport | None = None) -> None:
        key = settings.sarvam_api_key
        if key is None or not key.get_secret_value():
            raise ValueError("HISAI_SARVAM_API_KEY is not set")
        self._key = key.get_secret_value()
        self._base = settings.sarvam_base_url.rstrip("/")
        self._stt_model = settings.sarvam_stt_model
        self._tts_model = settings.sarvam_tts_model
        self._speaker = settings.sarvam_speaker
        self._transport = transport

    async def _post(self, path: str, **kwargs: object) -> httpx.Response:
        try:
            async with httpx.AsyncClient(timeout=TIMEOUT_S, transport=self._transport, trust_env=False) as client:
                response = await client.post(
                    f"{self._base}{path}", headers={"api-subscription-key": self._key}, **kwargs  # type: ignore[arg-type]
                )
        except httpx.HTTPError as exc:
            raise SpeechError(type(exc).__name__) from None  # never the request: it holds the key
        if response.status_code == 429:
            raise SpeechBusy
        if response.status_code != 200:
            raise SpeechError(str(response.status_code))
        return response

    async def transcribe(self, wav: bytes, language: str = "auto") -> tuple[str, str]:
        """(text, language code). Empty text means nothing was understood."""
        response = await self._post(
            "/speech-to-text",
            files={"file": ("speech.wav", wav, "audio/wav")},
            data={
                "model": self._stt_model,
                "mode": "codemix",
                "language_code": _LANGUAGES.get(language, "unknown"),
                "keyterms": json.dumps(HIS_KEYTERMS),
            },
        )
        body = response.json()
        text = body.get("transcript")
        code = body.get("language_code")
        return (" ".join(text.split()) if isinstance(text, str) else ""), (code if isinstance(code, str) else "")

    async def speak(self, text: str, language_code: str) -> bytes:
        """A WAV clip of `text`; `language_code` is hi-IN or en-IN."""
        response = await self._post(
            "/text-to-speech",
            json={
                "text": text,
                "target_language_code": language_code,
                "model": self._tts_model,
                "speaker": self._speaker,
                "speech_sample_rate": 22050,
                "output_audio_codec": "wav",
            },
        )
        audios = response.json().get("audios")
        if not isinstance(audios, list) or not audios:
            raise SpeechError("empty")
        try:
            return b"".join(base64.b64decode(part) for part in audios)
        except (ValueError, TypeError):
            raise SpeechError("bad audio") from None
