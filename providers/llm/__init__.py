"""Registry and metadata for LLM adapters."""

from . import gemini_text, gnani, sarvam, smallest_electron

REGISTRY = {
    "sarvam": sarvam,
    "gnani": gnani,
    "smallest_electron": smallest_electron,
    "gemini_text": gemini_text,
}

METADATA = {
    "sarvam": {
        "label": "Sarvam 105B",
        "models": sarvam.SUPPORTED_MODELS,
        "default_model": sarvam.DEFAULT_MODEL,
        "env_var": "SARVAM_API_KEY",
        "notes": "Indic-first conversational LLM (sarvam-105b-conversations).",
    },
    "gnani": {
        "label": "Gnani Evon 3.5",
        "models": gnani.SUPPORTED_MODELS,
        "default_model": gnani.DEFAULT_MODEL,
        "env_var": "GNANI_API_KEY",
        "notes": "Low-latency Indic voice-agent LLM (evon-v3.5).",
    },
    "smallest_electron": {
        "label": "Smallest Electron",
        "models": smallest_electron.SUPPORTED_MODELS,
        "default_model": smallest_electron.DEFAULT_MODEL,
        "env_var": "SMALLEST_API_KEY",
        "notes": "Ultra-fast conversational LLM served on /waves/v1.",
    },
    "gemini_text": {
        "label": "Gemini Text",
        "models": gemini_text.SUPPORTED_MODELS,
        "default_model": gemini_text.DEFAULT_MODEL,
        "env_var": "GEMINI_API_KEY",
        "notes": "Text track only (Gemini Live audio is benchmarked separately).",
    },
}
