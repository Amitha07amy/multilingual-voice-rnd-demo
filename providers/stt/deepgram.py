"""
Deepgram STT adapter (Nova-3 Multilingual default, Flux Multilingual supported).

Docs:
  - Nova-3 REST:  POST https://api.deepgram.com/v1/listen?model=nova-3&language=multi&smart_format=true
  - Flux WS:      wss://api.deepgram.com/v2/listen?model=flux-general-multi
                  (Flux is a streaming-only v2 WebSocket endpoint; when selected in batch
                   mode without the websockets package or streaming requested, we clearly
                   note the streaming requirement and expose the exact WS config.)
  - Auth header:  Authorization: Token <DEEPGRAM_API_KEY>
"""

from __future__ import annotations

import time
from typing import Optional

import requests

from ..env import get_api_key
from .base import STTResult, guess_mime

URL = "https://api.deepgram.com/v1/listen"
DEFAULT_MODEL = "nova-3"
SUPPORTED_MODELS = ["nova-3", "flux-general-multi"]


def transcribe(
    audio_bytes: bytes,
    filename: str = "audio.wav",
    language: Optional[str] = "multi",
    model: str = DEFAULT_MODEL,
    api_key: Optional[str] = None,
    smart_format: bool = True,
    **kwargs,
) -> STTResult:
    key = api_key or get_api_key("DEEPGRAM_API_KEY")
    if not key:
        return STTResult(
            provider="deepgram_stt",
            model=model,
            ok=False,
            error="DEEPGRAM_API_KEY not set (add it in the sidebar or .env)",
        )

    if model.startswith("flux"):
        return _transcribe_flux_notice(model=model, language=language, audio_bytes=audio_bytes, api_key=key)

    lang_param = (language or "multi").strip()
    if lang_param == "auto":
        lang_param = "multi"

    params = {
        "model": model,
        "language": lang_param,
        "smart_format": str(smart_format).lower(),
        "punctuate": "true",
    }
    headers = {
        "Authorization": f"Token {key}",
        "Content-Type": guess_mime(filename),
    }

    start = time.monotonic()
    try:
        resp = requests.post(URL, params=params, headers=headers, data=audio_bytes, timeout=60)
        latency_ms = (time.monotonic() - start) * 1000
        resp.raise_for_status()
        data = resp.json()

        metadata = data.get("metadata", {})
        duration_s = metadata.get("duration")
        channels = data.get("results", {}).get("channels") or []
        alt = channels[0]["alternatives"][0] if channels and channels[0].get("alternatives") else {}
        transcript = (alt.get("transcript") or "").strip()
        words = alt.get("words") or []
        confidence = alt.get("confidence")
        detected_langs = channels[0].get("detected_language") if channels else None
        languages = alt.get("languages") or ([detected_langs] if detected_langs else [])

        return STTResult(
            provider="deepgram_stt",
            model=model,
            ok=True,
            transcript=transcript,
            detected_language=", ".join(languages) if languages else lang_param,
            latency_ms=latency_ms,
            audio_duration_s=duration_s,
            confidence=confidence,
            words=words,
            raw={"request_id": metadata.get("request_id"), "model_info": metadata.get("model_info")},
        )
    except Exception as exc:  # noqa: BLE001
        return STTResult(
            provider="deepgram_stt",
            model=model,
            ok=False,
            latency_ms=(time.monotonic() - start) * 1000,
            error=f"{type(exc).__name__}: {exc}",
        )


def _transcribe_flux_notice(model: str, language: Optional[str], audio_bytes: bytes, api_key: str) -> STTResult:
    """Attempt streaming WebSocket call if websockets is installed, otherwise return a clear actionable message."""
    try:
        import asyncio
        import json
        import websockets  # type: ignore
    except ImportError:
        return STTResult(
            provider="deepgram_stt",
            model=model,
            ok=False,
            error=(
                "Deepgram Flux Multilingual uses the realtime WebSocket endpoint "
                "(wss://api.deepgram.com/v2/listen?model=flux-general-multi). "
                "Install `pip install websockets` to run Flux from uploaded audio, "
                "or select `nova-3` for REST batch mode."
            ),
        )

    ws_url = f"wss://api.deepgram.com/v2/listen?model={model}&encoding=linear16&sample_rate=16000"
    if language and language not in ("auto", "multi"):
        ws_url += f"&language={language}"

    start = time.monotonic()

    async def _run() -> tuple[str, dict]:
        transcripts: list[str] = []
        raw_meta: dict = {}
        async with websockets.connect(ws_url, additional_headers={"Authorization": f"Token {api_key}"}) as ws:
            chunk = 8192
            for i in range(0, len(audio_bytes), chunk):
                await ws.send(audio_bytes[i : i + chunk])
            await ws.send(json.dumps({"type": "CloseStream"}))
            async for msg in ws:
                if isinstance(msg, bytes):
                    continue
                payload = json.loads(msg)
                if payload.get("type") == "TurnInfo":
                    event = payload.get("event")
                    tr = (payload.get("transcript") or "").strip()
                    if event == "EndOfTurn" and tr:
                        transcripts.append(tr)
                elif payload.get("type") == "Connected":
                    raw_meta["request_id"] = payload.get("request_id")
        return " ".join(transcripts).strip(), raw_meta

    try:
        text, meta = asyncio.run(_run())
        return STTResult(
            provider="deepgram_stt",
            model=model,
            ok=True,
            transcript=text,
            detected_language=language or "multi",
            latency_ms=(time.monotonic() - start) * 1000,
            raw=meta,
        )
    except Exception as exc:  # noqa: BLE001
        return STTResult(
            provider="deepgram_stt",
            model=model,
            ok=False,
            latency_ms=(time.monotonic() - start) * 1000,
            error=f"{type(exc).__name__}: {exc}",
        )
