"""
Speechmatics Batch STT adapter (Melia 1 default).

Docs:
  - Create job: POST https://{region}.asr.api.speechmatics.com/v2/jobs
  - Poll job:   GET  https://{region}.asr.api.speechmatics.com/v2/jobs/{id}
  - Transcript: GET  https://{region}.asr.api.speechmatics.com/v2/jobs/{id}/transcript
  - Auth:       Authorization: Bearer <SPEECHMATICS_API_KEY>

Model "melia-1" with language "multi" handles multilingual recognition and
code-switching across 55+ languages.
"""

from __future__ import annotations

import json
import os
import time
from typing import Optional

import requests

from ..env import get_api_key
from .base import STTResult, guess_mime

DEFAULT_MODEL = "melia-1"
DEFAULT_REGION = "eu1"
SUPPORTED_MODELS = ["melia-1"]


def _base_url() -> str:
    region = os.environ.get("SPEECHMATICS_REGION", DEFAULT_REGION).strip() or DEFAULT_REGION
    return f"https://{region}.asr.api.speechmatics.com/v2"


def transcribe(
    audio_bytes: bytes,
    filename: str = "audio.wav",
    language: Optional[str] = "multi",
    model: str = DEFAULT_MODEL,
    api_key: Optional[str] = None,
    poll_interval_s: float = 1.0,
    max_wait_s: float = 90.0,
    **kwargs,
) -> STTResult:
    key = api_key or get_api_key("SPEECHMATICS_API_KEY")
    if not key:
        return STTResult(
            provider="speechmatics",
            model=model,
            ok=False,
            error="SPEECHMATICS_API_KEY not set (add it in the sidebar or .env)",
        )

    base = _base_url()
    headers = {"Authorization": f"Bearer {key}"}
    lang_code = language.strip() if language and language.strip() else "multi"
    if lang_code == "auto":
        lang_code = "multi"

    config = {
        "type": "transcription",
        "transcription_config": {
            "model": model,
            "language": lang_code,
        },
    }

    start = time.monotonic()
    try:
        create_resp = requests.post(
            f"{base}/jobs",
            headers=headers,
            files={
                "data_file": (filename, audio_bytes, guess_mime(filename)),
                "config": (None, json.dumps(config), "application/json"),
            },
            timeout=60,
        )
        create_resp.raise_for_status()
        job_id = create_resp.json()["id"]

        deadline = time.monotonic() + max_wait_s
        duration_s = None
        while time.monotonic() < deadline:
            status_resp = requests.get(f"{base}/jobs/{job_id}", headers=headers, timeout=30)
            status_resp.raise_for_status()
            job = status_resp.json().get("job", {})
            duration_s = job.get("duration")
            status = job.get("status")
            if status == "done":
                break
            if status in ("rejected", "expired", "deleted"):
                raise RuntimeError(f"Speechmatics job {status}: {job}")
            time.sleep(poll_interval_s)
        else:
            raise TimeoutError(f"Speechmatics job did not finish within {max_wait_s:.0f}s")

        tr_resp = requests.get(
            f"{base}/jobs/{job_id}/transcript",
            headers=headers,
            params={"format": "json-v2"},
            timeout=30,
        )
        tr_resp.raise_for_status()
        tr_data = tr_resp.json()
        latency_ms = (time.monotonic() - start) * 1000

        results = tr_data.get("results") or []
        parts: list[str] = []
        words: list[dict] = []
        confs: list[float] = []
        detected_langs: set[str] = set()
        for item in results:
            alts = item.get("alternatives") or []
            if not alts:
                continue
            alt = alts[0]
            content = alt.get("content", "")
            item_type = item.get("type")
            if item_type == "punctuation":
                if parts:
                    parts[-1] = parts[-1] + content
                else:
                    parts.append(content)
            else:
                parts.append(content)
                words.append(
                    {
                        "word": content,
                        "start": item.get("start_time"),
                        "end": item.get("end_time"),
                        "confidence": alt.get("confidence"),
                    }
                )
            if isinstance(alt.get("confidence"), (int, float)):
                confs.append(float(alt["confidence"]))
            if alt.get("language"):
                detected_langs.add(alt["language"])

        transcript = " ".join(parts).strip()
        avg_conf = sum(confs) / len(confs) if confs else None
        detected = ", ".join(sorted(detected_langs)) if detected_langs else lang_code

        return STTResult(
            provider="speechmatics",
            model=model,
            ok=True,
            transcript=transcript,
            detected_language=detected,
            latency_ms=latency_ms,
            audio_duration_s=duration_s,
            confidence=avg_conf,
            words=words,
            raw={"job_id": job_id, "region": os.environ.get("SPEECHMATICS_REGION", DEFAULT_REGION)},
        )
    except Exception as exc:  # noqa: BLE001
        return STTResult(
            provider="speechmatics",
            model=model,
            ok=False,
            latency_ms=(time.monotonic() - start) * 1000,
            error=f"{type(exc).__name__}: {exc}",
        )
