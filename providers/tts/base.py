"""
Common contract for all TTS adapters in providers/tts/.

Every adapter exposes:
    synthesize(text, voice=None, language=None, model=None, api_key=None, **kwargs) -> TTSResult
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class TTSResult:
    provider: str
    model: str
    ok: bool
    audio_bytes: bytes = b""
    audio_format: str = "mp3"
    ttfb_ms: float = 0.0
    total_latency_ms: float = 0.0
    voice: str = ""
    char_count: int = 0
    chars_per_sec: Optional[float] = None
    error: str = ""
    raw: dict[str, Any] = field(default_factory=dict)
