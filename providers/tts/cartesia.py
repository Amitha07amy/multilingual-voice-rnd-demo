"""
Cartesia Sonic 3.6 TTS adapter.

Docs:
  - Bytes endpoint: POST https://api.cartesia.ai/tts/bytes
  - Voices list:    GET  https://api.cartesia.ai/voices
  - Headers:
      Authorization: Bearer <CARTESIA_API_KEY>
      Cartesia-Version: 2026-08-14
  - Model: sonic-3.6 (default)
"""

from __future__ import annotations

import time
from typing import Optional

import requests

from ..env import get_api_key
from .base import TTSResult

BYTES_URL = "https://api.cartesia.ai/tts/bytes"
VOICES_URL = "https://api.cartesia.ai/voices"
API_VERSION = "2026-08-14"
DEFAULT_MODEL = "sonic-3.6"
SUPPORTED_MODELS = ["sonic-3.6", "sonic-3", "sonic-preview"]

_DEFAULT_VOICE_CACHE: dict[str, str] = {}


def _resolve_voice_id(api_key: str, language: Optional[str], requested_voice: Optional[str]) -> str:
    if requested_voice and requested_voice.strip() and requested_voice.strip().lower() != "auto":
        return requested_voice.strip()

    lang_key = (language or "en").split("-")[0].lower()
    if lang_key in _DEFAULT_VOICE_CACHE:
        return _DEFAULT_VOICE_CACHE[lang_key]

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Cartesia-Version": API_VERSION,
    }
    resp = requests.get(VOICES_URL, headers=headers, timeout=15)
    resp.raise_for_status()
    payload = resp.json()
    voices = payload.get("data") if isinstance(payload, dict) else payload
    if not voices:
        raise RuntimeError("No voices returned by Cartesia /voices endpoint; provide a voice_id.")

    chosen = None
    for v in voices:
        if str(v.get("language", "")).lower().startswith(lang_key):
            chosen = v.get("id")
            break
    if not chosen:
        chosen = voices[0].get("id")
    if chosen:
        _DEFAULT_VOICE_CACHE[lang_key] = chosen
    return chosen


def synthesize(
    text: str,
    voice: Optional[str] = "auto",
    language: Optional[str] = "en",
    model: str = DEFAULT_MODEL,
    api_key: Optional[str] = None,
    **kwargs,
) -> TTSResult:
    key = api_key or get_api_key("CARTESIA_API_KEY")
    if not key:
        return TTSResult(
            provider="cartesia",
            model=model,
            ok=False,
            char_count=len(text),
            error="CARTESIA_API_KEY not set (add it in the sidebar or .env)",
        )

    start = time.monotonic()
    try:
        voice_id = _resolve_voice_id(key, language, voice)
        # Re-anchor timer right before synthesis so one-time voice lookup doesn't skew TTFB.
        start = time.monotonic()
        headers = {
            "Authorization": f"Bearer {key}",
            "Cartesia-Version": API_VERSION,
            "Content-Type": "application/json",
        }
        payload: dict = {
            "model_id": model,
            "transcript": text,
            "voice": {"mode": "id", "id": voice_id},
            "output_format": {
                "container": "wav",
                "encoding": "pcm_s16le",
                "sample_rate": int(kwargs.get("sample_rate", 24000)),
            },
        }
        if language and language.lower() not in ("auto", "multi", ""):
            payload["language"] = language.split("-")[0].lower()

        resp = requests.post(BYTES_URL, headers=headers, json=payload, stream=True, timeout=60)
        resp.raise_for_status()

        chunks: list[bytes] = []
        ttfb_ms = 0.0
        for chunk in resp.iter_content(chunk_size=4096):
            if chunk:
                if not chunks:
                    ttfb_ms = (time.monotonic() - start) * 1000
                chunks.append(chunk)
        total_ms = (time.monotonic() - start) * 1000
        audio = b"".join(chunks)
        cps = (len(text) / (total_ms / 1000)) if total_ms > 0 else None

        return TTSResult(
            provider="cartesia",
            model=model,
            ok=True,
            audio_bytes=audio,
            audio_format="wav",
            ttfb_ms=ttfb_ms or total_ms,
            total_latency_ms=total_ms,
            voice=voice_id,
            char_count=len(text),
            chars_per_sec=cps,
            raw={"sample_rate": payload["output_format"]["sample_rate"]},
        )
    except Exception as exc:  # noqa: BLE001
        total_ms = (time.monotonic() - start) * 1000
        return TTSResult(
            provider="cartesia",
            model=model,
            ok=False,
            total_latency_ms=total_ms,
            char_count=len(text),
            error=f"{type(exc).__name__}: {exc}",
        )
