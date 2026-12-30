"""
Smallest AI Lightning v3.1 TTS adapter.

Docs:
  - Unified REST TTS: POST https://api.smallest.ai/waves/v1/tts
  - Voice catalog:    GET  https://api.smallest.ai/waves/v1/lightning-v3.1-pro/get_voices
  - Auth:             Authorization: Bearer <SMALLEST_API_KEY>
  - Models:           lightning_v3.1_pro (default), lightning_v3.1_pro_10_26
"""

from __future__ import annotations

import time
from typing import Optional

import requests

from ..env import get_api_key
from .base import TTSResult

URL = "https://api.smallest.ai/waves/v1/tts"
DEFAULT_MODEL = "lightning_v3.1_pro"
SUPPORTED_MODELS = ["lightning_v3.1_pro", "lightning_v3.1_pro_10_26"]
DEFAULT_VOICE = "meher"
SUGGESTED_VOICES = ["meher", "kaitlyn", "blake", "sophie", "aarav", "ananya"]


def synthesize(
    text: str,
    voice: Optional[str] = DEFAULT_VOICE,
    language: Optional[str] = None,
    model: str = DEFAULT_MODEL,
    api_key: Optional[str] = None,
    sample_rate: int = 24000,
    **kwargs,
) -> TTSResult:
    key = api_key or get_api_key("SMALLEST_API_KEY")
    if not key:
        return TTSResult(
            provider="smallest_lightning",
            model=model,
            ok=False,
            char_count=len(text),
            error="SMALLEST_API_KEY not set (add it in the sidebar or .env)",
        )

    voice_id = (voice or DEFAULT_VOICE).strip() or DEFAULT_VOICE
    if voice_id.lower() == "auto":
        voice_id = DEFAULT_VOICE

    payload = {
        "text": text,
        "voice_id": voice_id,
        "model": model,
        "sample_rate": sample_rate,
        "output_format": "wav",
    }
    if language and language.lower() not in ("auto", "multi", ""):
        payload["language"] = language.split("-")[0].lower()

    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }

    start = time.monotonic()
    try:
        resp = requests.post(URL, headers=headers, json=payload, stream=True, timeout=60)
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
            provider="smallest_lightning",
            model=model,
            ok=True,
            audio_bytes=audio,
            audio_format="wav",
            ttfb_ms=ttfb_ms or total_ms,
            total_latency_ms=total_ms,
            voice=voice_id,
            char_count=len(text),
            chars_per_sec=cps,
            raw={"sample_rate": sample_rate},
        )
    except Exception as exc:  # noqa: BLE001
        total_ms = (time.monotonic() - start) * 1000
        return TTSResult(
            provider="smallest_lightning",
            model=model,
            ok=False,
            total_latency_ms=total_ms,
            voice=voice_id,
            char_count=len(text),
            error=f"{type(exc).__name__}: {exc}",
        )
