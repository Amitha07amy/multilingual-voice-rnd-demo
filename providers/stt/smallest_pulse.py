"""
Smallest AI Pulse STT adapter.

Docs:
  - REST Pre-recorded: POST https://api.smallest.ai/waves/v1/stt/
  - Auth:              Authorization: Bearer <SMALLEST_API_KEY>
  - Body:              raw audio bytes with Content-Type: application/octet-stream
  - Query params:      model=pulse|pulse-pro, language=multi|en|hi|ta|..., word_timestamps=true
"""

from __future__ import annotations

import time
from typing import Optional

import requests

from ..env import get_api_key
from .base import STTResult

URL = "https://api.smallest.ai/waves/v1/stt/"
DEFAULT_MODEL = "pulse"
SUPPORTED_MODELS = ["pulse", "pulse-pro"]


def transcribe(
    audio_bytes: bytes,
    filename: str = "audio.wav",
    language: Optional[str] = "multi",
    model: str = DEFAULT_MODEL,
    api_key: Optional[str] = None,
    word_timestamps: bool = True,
    **kwargs,
) -> STTResult:
    key = api_key or get_api_key("SMALLEST_API_KEY")
    if not key:
        return STTResult(
            provider="smallest_pulse",
            model=model,
            ok=False,
            error="SMALLEST_API_KEY not set (add it in the sidebar or .env)",
        )

    lang_param = (language or "multi").strip().lower()
    if model == "pulse-pro":
        # pulse-pro is English-only; passing multi/other codes triggers 400 invalid_enum_value
        lang_param = "en"
    elif lang_param in ("multi", "auto", ""):
        # Smallest Pulse does not accept bare "multi"; use regional multi-* aggregators
        lang_param = "multi-indic"

    params = {
        "model": model,
        "language": lang_param,
        "word_timestamps": str(word_timestamps).lower(),
    }
    headers = {
        "Authorization": f"Bearer {key.strip()}",
        "Content-Type": "application/octet-stream",
    }

    start = time.monotonic()
    try:
        resp = requests.post(URL, params=params, headers=headers, data=audio_bytes, timeout=60)
        latency_ms = (time.monotonic() - start) * 1000
        if not resp.ok:
            snippet = resp.text[:400].replace("\n", " ")
            return STTResult(
                provider="smallest_pulse",
                model=model,
                ok=False,
                latency_ms=latency_ms,
                error=f"HTTP {resp.status_code}: {snippet}",
            )
        data = resp.json()

        transcript = (
            data.get("transcription")
            or data.get("text")
            or data.get("transcript")
            or ""
        ).strip()
        words = data.get("words") or []
        confs = [float(w["confidence"]) for w in words if isinstance(w.get("confidence"), (int, float))]
        avg_conf = sum(confs) / len(confs) if confs else data.get("confidence")
        detected = data.get("language") or lang_param
        duration_s = data.get("duration") or data.get("audio_duration")

        return STTResult(
            provider="smallest_pulse",
            model=model,
            ok=True,
            transcript=transcript,
            detected_language=str(detected),
            latency_ms=latency_ms,
            audio_duration_s=duration_s,
            confidence=avg_conf,
            words=words,
            raw={"filename": filename, "keys": list(data.keys())},
        )
    except Exception as exc:  # noqa: BLE001
        return STTResult(
            provider="smallest_pulse",
            model=model,
            ok=False,
            latency_ms=(time.monotonic() - start) * 1000,
            error=f"{type(exc).__name__}: {exc}",
        )
