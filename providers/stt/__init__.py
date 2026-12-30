"""Registry and metadata for STT adapters."""

from . import deepgram, gladia, smallest_pulse, speechmatics

REGISTRY = {
    "gladia": gladia,
    "speechmatics": speechmatics,
    "smallest_pulse": smallest_pulse,
    "deepgram_stt": deepgram,
}

METADATA = {
    "gladia": {
        "label": "Gladia Solaria-3",
        "models": gladia.SUPPORTED_MODELS,
        "default_model": gladia.DEFAULT_MODEL,
        "env_var": "GLADIA_API_KEY",
        "notes": "Solaria-3 excels on EN/FR/DE/ES/IT; switch to solaria-1 for Indic/code-switching.",
    },
    "speechmatics": {
        "label": "Speechmatics Melia 1",
        "models": speechmatics.SUPPORTED_MODELS,
        "default_model": speechmatics.DEFAULT_MODEL,
        "env_var": "SPEECHMATICS_API_KEY",
        "notes": "Multilingual code-switching across 55+ languages (language='multi').",
    },
    "smallest_pulse": {
        "label": "Smallest AI Pulse",
        "models": smallest_pulse.SUPPORTED_MODELS,
        "default_model": smallest_pulse.DEFAULT_MODEL,
        "env_var": "SMALLEST_API_KEY",
        "notes": "Pulse (multilingual 30+ langs) or Pulse Pro (English high accuracy).",
    },
    "deepgram_stt": {
        "label": "Deepgram Nova-3 / Flux",
        "models": deepgram.SUPPORTED_MODELS,
        "default_model": deepgram.DEFAULT_MODEL,
        "env_var": "DEEPGRAM_API_KEY",
        "notes": "Nova-3 uses REST /v1/listen; Flux Multilingual uses streaming WS /v2/listen.",
    },
}
