"""
Google Cloud Text-to-Speech Chirp 3 HD adapter.

Docs:
  - REST endpoint: POST https://texttospeech.googleapis.com/v1/text:synthesize?key=<API_KEY>
  - Voice format:  <locale>-Chirp3-HD-<StarName>
                   e.g. en-IN-Chirp3-HD-Charon, hi-IN-Chirp3-HD-Kore, ta-IN-Chirp3-HD-Aoede,
                        en-US-Chirp3-HD-Puck
  - Env var:       GOOGLE_CLOUD_TTS_API_KEY (falls back to GOOGLE_API_KEY)
"""

from __future__ import annotations

import base64
import time
from typing import Optional

import requests

from ..env import get_api_key
from .base import TTSResult

URL = "https://texttospeech.googleapis.com/v1/text:synthesize"
DEFAULT_MODEL = "chirp3-hd"
SUPPORTED_MODELS = ["chirp3-hd"]
SUGGESTED_VOICES = [
    "Charon", "Kore", "Puck", "Aoede", "Fenrir", "Leda", "Orus", "Zephyr",
]

LOCALE_MAP = {
    "en": "en-IN",
    "en-in": "en-IN",
    "en-us": "en-US",
    "hi": "hi-IN",
    "hi-in": "hi-IN",
    "ta": "ta-IN",
    "ta-in": "ta-IN",
    "gu": "gu-IN",
    "gu-in": "gu-IN",
    "mr": "mr-IN",
    "mr-in": "mr-IN",
    "bn": "bn-IN",
    "bn-in": "bn-IN",
    "ur": "ur-IN",
    "ur-in": "ur-IN",
}


def _resolve_voice(voice: Optional[str], language: Optional[str]) -> tuple[str, str]:
    raw_voice = (voice or "").strip()
    if "-Chirp3-HD-" in raw_voice:
        locale = raw_voice.split("-Chirp3-HD-")[0]
        return locale, raw_voice

    lang_key = (language or "en-IN").strip().lower()
    locale = LOCALE_MAP.get(lang_key, language if language and "-" in language else "en-IN")
    star = raw_voice if raw_voice and raw_voice.lower() != "auto" else "Charon"
    return locale, f"{locale}-Chirp3-HD-{star}"


def synthesize(
    text: str,
    voice: Optional[str] = "Charon",
    language: Optional[str] = "en-IN",
    model: str = DEFAULT_MODEL,
    api_key: Optional[str] = None,
    **kwargs,
) -> TTSResult:
    key = api_key or get_api_key(("GOOGLE_CLOUD_TTS_API_KEY", "GOOGLE_API_KEY"))
    if not key:
        return TTSResult(
            provider="google_chirp3",
            model=model,
            ok=False,
            char_count=len(text),
            error="GOOGLE_CLOUD_TTS_API_KEY / GOOGLE_API_KEY not set (add it in the sidebar or .env)",
        )

    locale, voice_name = _resolve_voice(voice, language)
    payload = {
        "input": {"text": text},
        "voice": {
            "languageCode": locale,
            "name": voice_name,
        },
        "audioConfig": {
            "audioEncoding": "MP3",
        },
    }

    start = time.monotonic()
    try:
        resp = requests.post(URL, params={"key": key}, json=payload, timeout=60)
        total_ms = (time.monotonic() - start) * 1000
        resp.raise_for_status()
        data = resp.json()
        audio_b64 = data.get("audioContent", "")
        audio = base64.b64decode(audio_b64) if audio_b64 else b""
        cps = (len(text) / (total_ms / 1000)) if total_ms > 0 else None

        return TTSResult(
            provider="google_chirp3",
            model=model,
            ok=bool(audio),
            audio_bytes=audio,
            audio_format="mp3",
            # REST synthesize returns full base64 audio in one JSON object.
            ttfb_ms=total_ms,
            total_latency_ms=total_ms,
            voice=voice_name,
            char_count=len(text),
            chars_per_sec=cps,
            raw={"locale": locale, "ttfb_note": "REST JSON response (TTFB == total latency)"},
        )
    except Exception as exc:  # noqa: BLE001
        total_ms = (time.monotonic() - start) * 1000
        return TTSResult(
            provider="google_chirp3",
            model=model,
            ok=False,
            total_latency_ms=total_ms,
            voice=voice_name,
            char_count=len(text),
            error=f"{type(exc).__name__}: {exc}",
        )
