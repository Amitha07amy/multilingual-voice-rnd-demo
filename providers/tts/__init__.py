"""Registry and metadata for TTS adapters."""

from . import cartesia, deepgram, google_chirp3, smallest_lightning

REGISTRY = {
    "cartesia": cartesia,
    "smallest_lightning": smallest_lightning,
    "google_chirp3": google_chirp3,
    "deepgram_tts": deepgram,
}

METADATA = {
    "cartesia": {
        "label": "Cartesia Sonic 3.6",
        "models": cartesia.SUPPORTED_MODELS,
        "default_model": cartesia.DEFAULT_MODEL,
        "env_var": "CARTESIA_API_KEY",
        "default_voice": "auto",
        "notes": "Low-latency streaming WAV via /tts/bytes (auto-resolves voice if set to 'auto').",
    },
    "smallest_lightning": {
        "label": "Smallest AI Lightning v3.1",
        "models": smallest_lightning.SUPPORTED_MODELS,
        "default_model": smallest_lightning.DEFAULT_MODEL,
        "env_var": "SMALLEST_API_KEY",
        "default_voice": smallest_lightning.DEFAULT_VOICE,
        "notes": "Fast Indic & English synthesis via /waves/v1/tts.",
    },
    "google_chirp3": {
        "label": "Google Cloud Chirp 3 HD",
        "models": google_chirp3.SUPPORTED_MODELS,
        "default_model": google_chirp3.DEFAULT_MODEL,
        "env_var": "GOOGLE_CLOUD_TTS_API_KEY / GOOGLE_API_KEY",
        "default_voice": "Charon",
        "notes": "30 HD stellar voices across locales (e.g. en-IN-Chirp3-HD-Charon, hi-IN-Chirp3-HD-Kore).",
    },
    "deepgram_tts": {
        "label": "Deepgram Aura-2",
        "models": deepgram.SUPPORTED_MODELS,
        "default_model": deepgram.DEFAULT_MODEL,
        "env_var": "DEEPGRAM_API_KEY",
        "default_voice": deepgram.DEFAULT_MODEL,
        "notes": "Low-latency conversational English TTS via /v1/speak.",
    },
}
