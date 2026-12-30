# Provider adapter contract

Every adapter returns a typed dataclass and captures HTTP/network errors cleanly instead of crashing the demo:

- `providers/stt/<name>.py`: `transcribe(audio_bytes, filename="audio.wav", language=None, model=None, api_key=None, **kwargs) -> STTResult`
- `providers/tts/<name>.py`: `synthesize(text, voice=None, language=None, model=None, api_key=None, **kwargs) -> TTSResult`
- `providers/llm/<name>.py`: `generate(messages, model=None, api_key=None, **kwargs) -> LLMResult`

All adapters use plain `requests` (zero extra SDK installs required) and resolve keys from session overrides (Streamlit sidebar) or environment / `.env`.

## Implemented providers

### STT (`providers/stt/`)
| File | Provider | Models | Env var |
|---|---|---|---|
| `stt/gladia.py` | Gladia | `solaria-3` (default), `solaria-1` | `GLADIA_API_KEY` |
| `stt/speechmatics.py` | Speechmatics | `melia-1` | `SPEECHMATICS_API_KEY` (+ optional `SPEECHMATICS_REGION`, default `eu1`) |
| `stt/smallest_pulse.py` | Smallest AI | `pulse` (default), `pulse-pro` | `SMALLEST_API_KEY` |
| `stt/deepgram.py` | Deepgram | `nova-3` (REST), `flux-general-multi` (WS v2; requires `websockets`) | `DEEPGRAM_API_KEY` |

> **Note:** Gladia `solaria-3` specializes in EN/FR/DE/ES/IT; switch the model selector to `solaria-1` for 100+ language Indic / code-switching audio.

### LLM (`providers/llm/`)
| File | Provider | Default model | Env var |
|---|---|---|---|
| `llm/sarvam.py` | Sarvam 105B Conversations | `sarvam-105b-conversations` | `SARVAM_API_KEY` |
| `llm/gnani.py` | Gnani Evon 3.5 | `evon-v3.5` | `GNANI_API_KEY` |
| `llm/smallest_electron.py` | Smallest AI Electron | `electron` | `SMALLEST_API_KEY` |
| `llm/gemini_text.py` | Gemini Text | `gemini-2.5-flash` | `GEMINI_API_KEY` |

### TTS (`providers/tts/`)
| File | Provider | Default model | Env var |
|---|---|---|---|
| `tts/cartesia.py` | Cartesia Sonic 3.6 | `sonic-3.6` | `CARTESIA_API_KEY` |
| `tts/smallest_lightning.py` | Smallest AI Lightning v3.1 | `lightning_v3.1_pro` | `SMALLEST_API_KEY` |
| `tts/google_chirp3.py` | Google Cloud Chirp 3 HD | `chirp3-hd` (`<locale>-Chirp3-HD-<Voice>`) | `GOOGLE_CLOUD_TTS_API_KEY` / `GOOGLE_API_KEY` |
| `tts/deepgram.py` | Deepgram Aura-2 | `aura-2-thalia-en` | `DEEPGRAM_API_KEY` |
