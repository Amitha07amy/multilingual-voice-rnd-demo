"""
Lightweight .env loader and API key resolver.

Uses python-dotenv when installed, with a zero-dependency parser fallback so
the demo works out of the box even before installing optional packages.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Mapping, Optional


ENV_PATH = Path(__file__).resolve().parent.parent / ".env"

PROVIDER_KEYS = {
    # LLMs
    "sarvam": ("SARVAM_API_KEY",),
    "gnani": ("GNANI_API_KEY",),
    "smallest_electron": ("SMALLEST_API_KEY",),
    "gemini_text": ("GEMINI_API_KEY",),
    # STT
    "gladia": ("GLADIA_API_KEY",),
    "speechmatics": ("SPEECHMATICS_API_KEY",),
    "smallest_pulse": ("SMALLEST_API_KEY",),
    "deepgram_stt": ("DEEPGRAM_API_KEY",),
    # TTS
    "cartesia": ("CARTESIA_API_KEY",),
    "smallest_lightning": ("SMALLEST_API_KEY",),
    "google_chirp3": ("GOOGLE_CLOUD_TTS_API_KEY", "GOOGLE_API_KEY"),
    "deepgram_tts": ("DEEPGRAM_API_KEY",),
}


def load_env_file(path: Optional[Path] = None, override: bool = False) -> None:
    """Populate os.environ from .env without failing if python-dotenv is absent."""
    env_file = Path(path) if path else ENV_PATH
    try:
        from dotenv import load_dotenv  # type: ignore

        load_dotenv(dotenv_path=env_file, override=override)
        return
    except ImportError:
        pass

    if not env_file.exists():
        return

    for raw_line in env_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and (override or key not in os.environ):
            os.environ[key] = value


def get_api_key(
    env_names: str | tuple[str, ...],
    overrides: Optional[Mapping[str, str]] = None,
) -> Optional[str]:
    """Return the first non-empty API key from session overrides or os.environ."""
    names = (env_names,) if isinstance(env_names, str) else tuple(env_names)
    for name in names:
        if overrides and overrides.get(name):
            val = overrides[name].strip()
            if val:
                return val
    for name in names:
        val = os.environ.get(name, "").strip()
        if val:
            return val
    return None


def provider_configured(
    provider_id: str,
    overrides: Optional[Mapping[str, str]] = None,
) -> bool:
    names = PROVIDER_KEYS.get(provider_id, ())
    return bool(get_api_key(names, overrides=overrides))


def required_env_label(provider_id: str) -> str:
    names = PROVIDER_KEYS.get(provider_id, ())
    return " / ".join(names)
