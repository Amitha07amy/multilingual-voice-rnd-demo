"""
Common contract for all STT adapters in providers/stt/.

Every adapter exposes:
    transcribe(audio_bytes, filename="audio.wav", language=None, model=None, api_key=None, **kwargs) -> STTResult
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class STTResult:
    provider: str
    model: str
    ok: bool
    transcript: str = ""
    detected_language: str = ""
    latency_ms: float = 0.0
    audio_duration_s: Optional[float] = None
    confidence: Optional[float] = None
    words: list[dict[str, Any]] = field(default_factory=list)
    error: str = ""
    raw: dict[str, Any] = field(default_factory=dict)


def guess_mime(filename: str) -> str:
    ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else "wav"
    return {
        "wav": "audio/wav",
        "mp3": "audio/mpeg",
        "m4a": "audio/mp4",
        "ogg": "audio/ogg",
        "webm": "audio/webm",
        "flac": "audio/flac",
    }.get(ext, "application/octet-stream")
