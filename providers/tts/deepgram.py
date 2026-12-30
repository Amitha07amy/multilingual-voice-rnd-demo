"""
Deepgram TTS adapter (Aura-2 default).

Docs:
  - REST endpoint: POST https://api.deepgram.com/v1/speak?model=aura-2-thalia-en
  - Auth header:   Authorization: Token <DEEPGRAM_API_KEY>
"""

from __future__ import annotations

import time
from typing import Optional

import requests

from ..env import get_api_key
from .base import TTSResult

URL = "https://api.deepgram.com/v1/speak"
DEFAULT_MODEL = "aura-2-thalia-en"
SUPPORTED_MODELS = [
    "aura-2-thalia-en",
    "aura-2-asteria-en",
    "aura-2-luna-en",
    "aura-2-orion-en",
    "aura-asteria-en",
    "aura-luna-en",
]


def synthesize(
    text: str,
    voice: Optional[str] = None,
    language: Optional[str] = None,
    model: str = DEFAULT_MODEL,
    api_key: Optional[str] = None,
    **kwargs,
) -> TTSResult:
    key = api_key or get_api_key("DEEPGRAM_API_KEY")
    if not key:
        return TTSResult(
            provider="deepgram_tts",
            model=model,
            ok=False,
            char_count=len(text),
            error="DEEPGRAM_API_KEY not set (add it in the sidebar or .env)",
        )

    selected_model = voice.strip() if voice and voice.strip() and voice.strip().startswith("aura") else model
    params = {"model": selected_model}
    headers = {
        "Authorization": f"Token {key}",
        "Content-Type": "application/json",
    }

    start = time.monotonic()
    try:
        resp = requests.post(URL, params=params, headers=headers, json={"text": text}, stream=True, timeout=60)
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
            provider="deepgram_tts",
            model=selected_model,
            ok=True,
            audio_bytes=audio,
            audio_format="mp3",
            ttfb_ms=ttfb_ms or total_ms,
            total_latency_ms=total_ms,
            voice=selected_model,
            char_count=len(text),
            chars_per_sec=cps,
            raw={"content_type": resp.headers.get("Content-Type", "audio/mpeg")},
        )
    except Exception as exc:  # noqa: BLE001
        total_ms = (time.monotonic() - start) * 1000
        return TTSResult(
            provider="deepgram_tts",
            model=selected_model,
            ok=False,
            total_latency_ms=total_ms,
            voice=selected_model,
            char_count=len(text),
            error=f"{type(exc).__name__}: {exc}",
        )
