"""
Gladia STT adapter (Solaria-3 default, Solaria-1 optional).

Docs:
  - Upload:       POST https://api.gladia.io/v2/upload
  - Pre-recorded: POST https://api.gladia.io/v2/pre-recorded
  - Auth header:  x-gladia-key: <GLADIA_API_KEY>

Note on models:
  - solaria-3: specialized high-accuracy pre-recorded model (EN, FR, DE, ES, IT).
  - solaria-1: generalist 100+ language model (recommended for Indic / code-switching).
"""

from __future__ import annotations

import os
import time
from typing import Optional

import requests

from ..env import get_api_key
from .base import STTResult, guess_mime

REGION_BASE_URLS = {
    "global": "https://api.gladia.io",
    "eu": "https://eu.api.gladia.io",
    "us": "https://us.api.gladia.io",
}
DEFAULT_MODEL = "solaria-3"
SUPPORTED_MODELS = ["solaria-3", "solaria-1"]


def _candidate_base_urls() -> list[str]:
    region = os.environ.get("GLADIA_REGION", "").strip().lower()
    if region in REGION_BASE_URLS:
        return [REGION_BASE_URLS[region]]
    if region.startswith("eu"):
        return [REGION_BASE_URLS["eu"]]
    if region.startswith("us"):
        return [REGION_BASE_URLS["us"]]
    # Try global first, then EU and US regional clusters if a 401 is returned
    return [REGION_BASE_URLS["global"], REGION_BASE_URLS["eu"], REGION_BASE_URLS["us"]]


def transcribe(
    audio_bytes: bytes,
    filename: str = "audio.wav",
    language: Optional[str] = None,
    model: str = DEFAULT_MODEL,
    api_key: Optional[str] = None,
    poll_interval_s: float = 1.0,
    max_wait_s: float = 90.0,
    **kwargs,
) -> STTResult:
    key = api_key or get_api_key("GLADIA_API_KEY")
    if not key:
        return STTResult(
            provider="gladia",
            model=model,
            ok=False,
            error="GLADIA_API_KEY not set (add it in the sidebar or .env)",
        )

    headers = {"x-gladia-key": key.strip()}
    start = time.monotonic()
    try:
        # Step 1: upload audio file (with automatic EU/US cluster fallback on 401)
        upload_resp = None
        base_url = REGION_BASE_URLS["global"]
        tried_urls: list[str] = []
        for candidate in _candidate_base_urls():
            base_url = candidate
            tried_urls.append(candidate)
            upload_resp = requests.post(
                f"{base_url}/v2/upload",
                headers=headers,
                files={"audio": (filename, audio_bytes, guess_mime(filename))},
                timeout=60,
            )
            if upload_resp.status_code != 401:
                break

        if upload_resp is None or not upload_resp.ok:
            status = upload_resp.status_code if upload_resp is not None else 0
            snippet = upload_resp.text[:400].replace("\n", " ") if upload_resp is not None else "no response"
            hint = ""
            if status == 401:
                hint = (
                    f" (Tried endpoints: {', '.join(tried_urls)}. "
                    "Verify the key is active in your Gladia dashboard and not revoked/expired, "
                    "or set GLADIA_REGION=eu / GLADIA_REGION=us in .env.)"
                )
            return STTResult(
                provider="gladia",
                model=model,
                ok=False,
                latency_ms=(time.monotonic() - start) * 1000,
                error=f"HTTP {status} on /v2/upload: {snippet}{hint}",
            )

        upload_data = upload_resp.json()
        audio_url = upload_data["audio_url"]
        duration_s = upload_data.get("audio_metadata", {}).get("audio_duration")
        pre_recorded_url = f"{base_url}/v2/pre-recorded"

        # Step 2: create pre-recorded transcription job
        payload: dict = {"audio_url": audio_url, "model": model}
        if language and language.lower() not in ("auto", "multi", ""):
            payload["language_config"] = {
                "languages": [language],
                "code_switching": kwargs.get("code_switching", True),
            }
        else:
            payload["language_config"] = {
                "code_switching": True,
            }

        job_resp = requests.post(
            pre_recorded_url,
            headers={**headers, "Content-Type": "application/json"},
            json=payload,
            timeout=60,
        )
        if not job_resp.ok:
            snippet = job_resp.text[:400].replace("\n", " ")
            return STTResult(
                provider="gladia",
                model=model,
                ok=False,
                latency_ms=(time.monotonic() - start) * 1000,
                error=f"HTTP {job_resp.status_code} on /v2/pre-recorded: {snippet}",
            )
        job_data = job_resp.json()
        result_url = job_data.get("result_url") or f"{pre_recorded_url}/{job_data['id']}"

        # Step 3: poll until done
        deadline = time.monotonic() + max_wait_s
        data: dict = {}
        while time.monotonic() < deadline:
            poll_resp = requests.get(result_url, headers=headers, timeout=30)
            if not poll_resp.ok:
                snippet = poll_resp.text[:400].replace("\n", " ")
                return STTResult(
                    provider="gladia",
                    model=model,
                    ok=False,
                    latency_ms=(time.monotonic() - start) * 1000,
                    error=f"HTTP {poll_resp.status_code} polling result: {snippet}",
                )
            data = poll_resp.json()
            status = data.get("status")
            if status == "done":
                break
            if status == "error":
                raise RuntimeError(data.get("error_code") or f"Gladia job error: {data}")
            time.sleep(poll_interval_s)
        else:
            raise TimeoutError(f"Gladia job did not finish within {max_wait_s:.0f}s")

        latency_ms = (time.monotonic() - start) * 1000
        transcription = data.get("result", {}).get("transcription", {})
        transcript = transcription.get("full_transcript", "").strip()
        languages = transcription.get("languages") or []
        utterances = transcription.get("utterances") or []
        words = []
        confs = []
        for utt in utterances:
            for w in utt.get("words") or []:
                words.append(w)
                if isinstance(w.get("confidence"), (int, float)):
                    confs.append(float(w["confidence"]))
        avg_conf = sum(confs) / len(confs) if confs else None

        return STTResult(
            provider="gladia",
            model=model,
            ok=True,
            transcript=transcript,
            detected_language=", ".join(languages) if languages else (language or "auto"),
            latency_ms=latency_ms,
            audio_duration_s=duration_s,
            confidence=avg_conf,
            words=words,
            raw={"job_id": job_data.get("id"), "languages": languages},
        )
    except Exception as exc:  # noqa: BLE001
        return STTResult(
            provider="gladia",
            model=model,
            ok=False,
            latency_ms=(time.monotonic() - start) * 1000,
            error=f"{type(exc).__name__}: {exc}",
        )
