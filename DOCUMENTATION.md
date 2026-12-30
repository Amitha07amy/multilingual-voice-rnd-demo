# Multilingual Voice R&D Demo — Complete Technical & Non-Technical Documentation

This document explains **every component** of the Multilingual Voice Intelligence R&D Demo and Benchmark Platform in two layers throughout:

- **Plain English ("What it means for you"):** Written for stakeholders, product managers, executives, and demo presenters.
- **Technical Specification ("What it denotes technically"):** Written for engineers, ML/voice researchers, and developers maintaining or extending the platform.

---

## Table of Contents

1. [System Overview & End-to-End Flow](#1-system-overview--end-to-end-flow)
2. [Complete Project File Map](#2-complete-project-file-map)
3. [Configuration, Theme & API Key Management](#3-configuration-theme--api-key-management)
4. [Speech-to-Text (STT) Layer — All 4 Providers](#4-speech-to-text-stt-layer--all-4-providers)
5. [Large Language Model (LLM) Layer — All 4 Providers](#5-large-language-model-llm-layer--all-4-providers)
6. [Text-to-Speech (TTS) Layer — All 4 Providers](#6-text-to-speech-tts-layer--all-4-providers)
7. [Metrics, Word Diff & Heuristic Scoring Engine](#7-metrics-word-diff--heuristic-scoring-engine)
8. [Benchmark Datasets & Illustrative Demo Data](#8-benchmark-datasets--illustrative-demo-data)
9. [White-Background Analytics Charts (All 10 Plots)](#9-white-background-analytics-charts-all-10-plots)
10. [Interactive Web Dashboard (`app.py`)](#10-interactive-web-dashboard-apppy)
11. [Command-Line Benchmark Runner (`test_llms.py`)](#11-command-line-benchmark-runner-test_llmspy)
12. [CSV Log Schemas (`results/`)](#12-csv-log-schemas-results)
13. [Plain-English ↔ Technical Glossary](#13-plain-english--technical-glossary)
14. [Running, Troubleshooting & Known Caveats](#14-running-troubleshooting--known-caveats)

---

## 1. System Overview & End-to-End Flow

### Plain English
A modern voice assistant works like a three-person relay team:
1. **The Listener (STT — Speech-to-Text):** Listens to what a human says (including mixed Indian languages like Tamil-English or Hindi-English) and writes it down as text.
2. **The Brain (LLM — Large Language Model):** Reads the written text, understands what the user wants, remembers the conversation, decides whether to look up outside info (like weather), and writes the best reply.
3. **The Speaker (TTS — Text-to-Speech):** Reads the reply out loud in a natural, human-sounding voice.

This project lets you **test, listen to, compare, and graph 4 Listeners × 4 Brains × 4 Speakers** side-by-side so you can objectively prove *which combination is fastest, most accurate, and best for multilingual conversations*.

### Technical Specification
The system is a modular Python + Streamlit application backed by stateless REST provider adapters (using `requests` directly, with an optional `websockets` path for Deepgram Flux v2). Every adapter implements a normalized interface returning a typed dataclass, never crashes on HTTP/network errors, captures wall-clock monotonic latency (`time.monotonic()`), and writes structured observations to append-only CSV logs under `results/`.

```mermaid
flowchart LR
    U["User Audio (Mic / Upload)"] --> STT["STT Layer\n(Gladia · Speechmatics · Smallest Pulse · Deepgram)"]
    STT -->|"STTResult\n(transcript, latency_ms, conf)"| LLM["LLM Layer\n(Sarvam 105B · Gnani Evon 3.5 · Electron · Gemini Text)"]
    LLM -->|"LLMResult\n(text / tool_calls, latency_ms, tokens)"| TTS["TTS Layer\n(Cartesia Sonic 3.6 · Lightning v3.1 · Chirp 3 HD · Aura-2)"]
    TTS -->|"TTSResult\n(audio_bytes, ttfb_ms, total_ms)"| A["Audio Playback & Latency Waterfall"]

    STT --> M["Metrics Engine\n(WER · CER · RTF · Diff · Auto-Score)"]
    LLM --> M
    TTS --> M
    M --> CSV["Append-Only CSV Logs\n(results/*.csv)"]
    CSV --> UI["White-BG Plotly Analytics\n(ui/charts.py · app.py)"]
    SD["Illustrative Demo Data\n(providers/sample_data.py)"] -.->|"Fallback preview only"| UI
```

---

## 2. Complete Project File Map

| Path | Description | Technical Role |
|---|---|---|
| `app.py` | The interactive website you open in a browser. | Streamlit entrypoint containing sidebar key manager, 6 tabs, live pipeline fan-out, and CSV persistence. |
| `test_llms.py` | One-command tool to test all 4 AI brains from the terminal. | CLI batch runner executing `benchmarks/llm_test_cases.json` against `providers.llm.REGISTRY`. |
| `requirements.txt` | List of Python tools the app needs. | Pip dependency manifest (`streamlit`, `pandas`, `plotly`, `requests`, `numpy`, optional `python-dotenv`, `websockets`). |
| `.streamlit/config.toml` | Sets the app to a clean white background. | Streamlit light-theme configuration (`base="light"`, `#FFFFFF` canvas, `#2563EB` primary accent, `headless=true`). |
| `.env.example` | Blank template showing which API key names to fill in. | Safe-to-commit environment variable template (never holds real secrets). |
| `.env` *(user-created)* | Your private vault holding your real API keys. | Local dotenv file parsed by `providers/env.py`; **must never be committed or shared**. |
| `providers/env.py` | Finds API keys safely without exposing them in code. | Env loader (with zero-dependency fallback parser), key-mapping registry, and session override resolver. |
| `providers/metrics.py` | Scores accuracy, speed, differences, and response quality. | Pure-Python implementations of `WER`, `CER`, `RTF`, WAV duration parsing, HTML word-diff, and rule-based LLM heuristic scoring. |
| `providers/sample_data.py` | Realistic placeholder numbers so charts show up before live tests run. | Returns `DEMO_SAMPLE`-tagged DataFrames for STT, LLM, and TTS preview mode. |
| `providers/stt/base.py` | Shared blueprint every Listener (STT) returns. | `STTResult` dataclass and `guess_mime()` helper. |
| `providers/stt/__init__.py` | Directory listing of all 4 STT providers. | Exports `REGISTRY` (module map) and `METADATA` (UI labels, models, env var names, notes). |
| `providers/stt/gladia.py` | Gladia Listener adapter. | REST upload → async job → polling adapter for `solaria-3` and `solaria-1`. |
| `providers/stt/speechmatics.py` | Speechmatics Listener adapter. | Regional batch job multipart upload → poll → `json-v2` transcript adapter for `melia-1`. |
| `providers/stt/smallest_pulse.py` | Smallest AI Listener adapter. | Raw binary POST adapter for `pulse` and `pulse-pro`. |
| `providers/stt/deepgram.py` | Deepgram Listener adapter. | REST `/v1/listen` adapter for `nova-3` + optional WebSocket v2 path for `flux-general-multi`. |
| `providers/llm/base.py` | Shared blueprint every Brain (LLM) returns. | `LLMResult` dataclass, `_format_tool_calls()`, and `post_chat_completion()` HTTP normalizer. |
| `providers/llm/__init__.py` | Directory listing of all 4 LLM providers. | Exports `REGISTRY` and `METADATA`. |
| `providers/llm/sarvam.py` | Sarvam AI Brain adapter. | REST chat-completions adapter (`api-subscription-key` header) for `sarvam-105b-conversations` / `sarvam-105b`. |
| `providers/llm/gnani.py` | Gnani AI Brain adapter. | OpenAI-compatible adapter for `evon-v3.5` with `reasoning_effort="none"`. |
| `providers/llm/smallest_electron.py` | Smallest AI Brain adapter. | OpenAI-compatible adapter on `/waves/v1` for `electron`. |
| `providers/llm/gemini_text.py` | Google Gemini (text-only) Brain adapter. | OpenAI-compatible adapter on `generativelanguage.googleapis.com/v1beta/openai` for `gemini-2.5-flash`. |
| `providers/tts/base.py` | Shared blueprint every Speaker (TTS) returns. | `TTSResult` dataclass. |
| `providers/tts/__init__.py` | Directory listing of all 4 TTS providers. | Exports `REGISTRY` and `METADATA`. |
| `providers/tts/cartesia.py` | Cartesia Speaker adapter. | Streaming bytes synthesis (`sonic-3.6`) with `Cartesia-Version` header and cached `/voices` lookup. |
| `providers/tts/smallest_lightning.py` | Smallest AI Speaker adapter. | Streaming WAV synthesis (`lightning_v3.1_pro`) via `/waves/v1/tts`. |
| `providers/tts/google_chirp3.py` | Google Cloud Speaker adapter. | REST `text:synthesize` base64 MP3 adapter for `<locale>-Chirp3-HD-<StarName>`. |
| `providers/tts/deepgram.py` | Deepgram Speaker adapter. | Streaming MP3 synthesis (`aura-2-thalia-en`) via `/v1/speak`. |
| `ui/__init__.py` | Marks `ui/` as a Python package. | Package initializer for UI helpers. |
| `ui/charts.py` | Builds all 10 clean white-background charts. | Pure-white Plotly chart factory with fixed palette, delta math, radar normalization, and waterfall builder. |
| `benchmarks/llm_test_cases.json` | Standard quiz given to all 4 LLMs fairly. | 8 structured JSON chat-completion scenarios (including tool schema for `tool-001`). |
| `benchmarks/acknowledgement_test_cases.csv` | Reference table for backchannel vs interruption behavior. | 7 labeled turn-taking examples (`BACKCHANNEL`, `CONFIRMATION`, `INTERRUPTION`, `CORRECTION`, `NEW_REQUEST`, `ACKNOWLEDGEMENT`). |
| `results/*.csv` | Saved history of every real benchmark run. | Append-only CSV logs generated at runtime (`llm_benchmark_log.csv`, `stt_benchmark_log.csv`, `tts_benchmark_log.csv`, `pipeline_log.csv`). |
| `providers/README.md` | Quick developer cheat-sheet for adapters. | Concise adapter contract table. |
| `README.md` | Short starter setup guide. | Quick install & run instructions. |

---

## 3. Configuration, Theme & API Key Management

### 3.1 `providers/env.py`
- **Plain English:** Acts like a secure receptionist. Instead of hard-coding private passwords inside Python files, the code only stores the *label* of each key (like `"SARVAM_API_KEY"`). When a test runs, this helper looks for the real key first in the browser sidebar (if you pasted it for the current session), then in your computer's environment variables / `.env` file.
- **Technical Specification:**
  - `ENV_PATH`: resolves to `<project_root>/.env`.
  - `PROVIDER_KEYS`: maps each internal provider ID to a tuple of accepted environment variable names:
    - Shared keys: `SMALLEST_API_KEY` serves **3 providers** (`smallest_electron`, `smallest_pulse`, `smallest_lightning`). `DEEPGRAM_API_KEY` serves **2 providers** (`deepgram_stt`, `deepgram_tts`).
    - Fallback tuple: `google_chirp3` checks `("GOOGLE_CLOUD_TTS_API_KEY", "GOOGLE_API_KEY")` in order.
  - `load_env_file(path=None, override=False)`: uses `python-dotenv` if installed; otherwise runs a built-in parser that skips blank lines and `#` comments, splits on first `=`, strips surrounding quotes, and inserts into `os.environ` without overwriting existing values unless `override=True`.
  - `get_api_key(env_names, overrides=None)`: resolution precedence is **(1) `overrides` dict (Streamlit `st.session_state["api_keys"]`) → (2) `os.environ`**. Returns `None` if empty/whitespace.
  - `provider_configured(provider_id, overrides=None) -> bool`: checks whether any mapped env var resolves to a non-empty key.
  - `required_env_label(provider_id) -> str`: joins tuple names with `" / "` for error messages.

> **Security Rule:** Real keys must **never** be placed in `providers/env.py` or `.env.example`. Keys pasted in the Streamlit sidebar stay in RAM (`st.session_state`) for that session only and are never written to disk or CSV logs.

### 3.2 `.streamlit/config.toml`
- **Plain English:** Tells the dashboard to always use a clean, executive white presentation theme instead of dark mode.
- **Technical Specification:**
  - `base = "light"`, `primaryColor = "#2563EB"` (Royal Blue), `backgroundColor = "#FFFFFF"`, `secondaryBackgroundColor = "#F8FAFC"` (sidebar), `textColor = "#0F172A"`, `font = "sans serif"`, `headless = true`.

---

## 4. Speech-to-Text (STT) Layer — All 4 Providers

### 4.1 Common Contract (`providers/stt/base.py`)
Every STT adapter exposes:
```python
transcribe(audio_bytes, filename="audio.wav", language=None, model=None, api_key=None, **kwargs) -> STTResult
```

| Field on `STTResult` | Type | Description | Technical Meaning |
|---|---|---|---|
| `provider` | `str` | Which company's service ran. | Internal registry key (`gladia`, `speechmatics`, `smallest_pulse`, `deepgram_stt`). |
| `model` | `str` | Which specific AI version ran. | Exact model ID sent in the API request (e.g., `nova-3`, `melia-1`). |
| `ok` | `bool` | Did it succeed? | `True` if HTTP + parsing succeeded; `False` if missing key, timeout, or API error. |
| `transcript` | `str` | What the AI heard as text. | Final joined transcription string, whitespace-trimmed. |
| `detected_language` | `str` | What language(s) the AI thinks were spoken. | Vendor-reported language code(s), falling back to the requested hint. |
| `latency_ms` | `float` | How long it took in milliseconds (1000 ms = 1 sec). | Total end-to-end wall-clock duration via `time.monotonic()` (includes upload + polling for async APIs). |
| `audio_duration_s` | `Optional[float]` | Length of the audio clip in seconds. | Returned from vendor metadata when available (used for RTF). |
| `confidence` | `Optional[float]` | How sure the AI was (0 to 1; closer to 1 = more sure). | Mean of word-level confidence scores or utterance-level score. |
| `words` | `list[dict]` | Individual words with timestamps/confidence. | Raw vendor word-timing objects. |
| `error` | `str` | Friendly error message if it failed. | `"{ExceptionType}: {message}"` or missing-key instruction. |
| `raw` | `dict` | Extra vendor tracking details. | e.g., `job_id`, `request_id`, `languages`, `region`, `model_info`. |

`guess_mime(filename)` maps file extensions (`wav`, `mp3`, `m4a`, `ogg`, `webm`, `flac`) to standard MIME types (`audio/wav`, `audio/mpeg`, etc.) for multipart/binary HTTP headers.

### 4.2 Provider-by-Provider Comparison

| Provider | File | Default Model (Options) | Env Var | Mode / Protocol | Endpoint & Auth Header | Special Notes / Caveats |
|---|---|---|---|---|---|---|
| **Gladia** | `providers/stt/gladia.py` | `solaria-3` (`solaria-1`) | `GLADIA_API_KEY` | Async Batch (3 steps: upload → submit → poll) | `POST /v2/upload` → `POST /v2/pre-recorded` → `GET result_url` · Header: `x-gladia-key` | Polls every `1.0s` up to `90s`. **`solaria-3`** targets EN/FR/DE/ES/IT; switch to **`solaria-1`** for 100+ languages including Indic code-switching. Latency includes upload + queue wait + inference. |
| **Speechmatics** | `providers/stt/speechmatics.py` | `melia-1` | `SPEECHMATICS_API_KEY` (+ `SPEECHMATICS_REGION`, default `eu1`) | Async Batch (3 steps: submit multipart → poll → fetch transcript) | `POST https://{region}.asr.api.speechmatics.com/v2/jobs` → `GET /jobs/{id}` → `GET /jobs/{id}/transcript?format=json-v2` · Header: `Authorization: Bearer` | Uses `language: "multi"` for code-switching across 55+ languages. Joins punctuation tokens directly onto the preceding word (no stray space before `.` or `,`). |
| **Smallest AI Pulse** | `providers/stt/smallest_pulse.py` | `pulse` (`pulse-pro`) | `SMALLEST_API_KEY` | Sync REST (raw binary POST) | `POST https://api.smallest.ai/waves/v1/stt/?model=...&language=...&word_timestamps=true` · Header: `Authorization: Bearer`, `Content-Type: application/octet-stream` | Sends raw audio bytes directly in body (fast, single round-trip). `pulse` is multilingual (30+ languages); `pulse-pro` is English-focused high accuracy. |
| **Deepgram** | `providers/stt/deepgram.py` | `nova-3` (`flux-general-multi`) | `DEEPGRAM_API_KEY` | Sync REST (`nova-3`) or Streaming WebSocket v2 (`flux-*`) | `POST https://api.deepgram.com/v1/listen?model=nova-3&language=multi&smart_format=true&punctuate=true` · Header: `Authorization: Token` | **`flux-general-multi`** uses `wss://api.deepgram.com/v2/listen` and requires `pip install websockets`; if missing, returns an actionable message instead of crashing. Flux WS streams 8192-byte chunks (`linear16`, 16 kHz) and collects `TurnInfo` `EndOfTurn` transcripts. |

---

## 5. Large Language Model (LLM) Layer — All 4 Providers

### 5.1 Common Contract (`providers/llm/base.py`)
Every LLM adapter exposes:
```python
generate(messages, model=None, temperature=0.2, max_tokens=512, api_key=None, **kwargs) -> LLMResult
```

| Field on `LLMResult` | Type | Description | Technical Meaning |
|---|---|---|---|
| `provider` | `str` | Which AI brain answered. | Internal registry key (`sarvam`, `gnani`, `smallest_electron`, `gemini_text`). |
| `model` | `str` | Specific model version used. | Sent in JSON payload `"model"`. |
| `ok` | `bool` | Did it reply cleanly? | `True` on HTTP 2xx with non-empty `choices`; `False` otherwise. |
| `text` | `str` | The AI's written reply (or formatted tool call). | Normalized `choices[0].message.content`. Handles both string and list-of-blocks content; if empty and `tool_calls` exists, formats via `_format_tool_calls()`. |
| `latency_ms` | `float` | Time waited for the full reply (ms). | Wall-clock time around `requests.post(..., timeout=60)`. |
| `prompt_tokens` | `Optional[int]` | Size of the question sent (in word-pieces). | `usage.prompt_tokens`. |
| `completion_tokens` | `Optional[int]` | Size of the answer received (in word-pieces). | `usage.completion_tokens`. |
| `total_tokens` | `Optional[int]` | Combined input + output size (drives API cost). | `usage.total_tokens`. |
| `error` | `str` | Reason for failure (truncated HTTP body or exception). | `HTTP {code}: {snippet}` (first 400 chars) or `{Type}: {msg}`. |
| `raw` | `dict` | Extra metadata for grading tool calls. | `{"finish_reason": ..., "tool_calls": [...]}`. |

`_format_tool_calls(tool_calls)` renders OpenAI-style function calls into `[TOOL_CALL] <name>(<arguments>)` so humans can read them in tables and cards even when `message.content` is empty.

### 5.2 Provider-by-Provider Comparison

| Provider | File | Default Model (Options) | Env Var | Endpoint & Auth Header | Special Parameters & Notes |
|---|---|---|---|---|---|
| **Sarvam 105B** | `providers/llm/sarvam.py` | `sarvam-105b-conversations` (`sarvam-105b`) | `SARVAM_API_KEY` | `POST https://api.sarvam.ai/v1/chat/completions` · Header: `api-subscription-key: <key>` | Built for real-time Indian/code-mixed voice-agent workloads (32K context). Uses Sarvam's native header instead of Bearer. |
| **Gnani Evon 3.5** | `providers/llm/gnani.py` | `evon-v3.5` | `GNANI_API_KEY` | `POST https://api.vachana.ai/v1/chat/completions` · Header: `Authorization: Bearer` | Passes `reasoning_effort="none"` by default for lowest voice-turn latency. |
| **Smallest Electron** | `providers/llm/smallest_electron.py` | `electron` | `SMALLEST_API_KEY` | `POST https://api.smallest.ai/waves/v1/chat/completions` · Header: `Authorization: Bearer` | Note `/waves/v1` base path (not `/v1`). Optimized for ultra-low-latency conversational turns. |
| **Gemini Text** | `providers/llm/gemini_text.py` | `gemini-2.5-flash` (`gemini-2.5-pro`, `gemini-2.0-flash`) | `GEMINI_API_KEY` | `POST https://generativelanguage.googleapis.com/v1beta/openai/chat/completions` · Header: `Authorization: Bearer` | **Text track only.** Google's *Gemini Live* (end-to-end audio-to-audio WebSocket) is intentionally kept separate for apples-to-apples comparison against the 3 text LLMs. |

---

## 6. Text-to-Speech (TTS) Layer — All 4 Providers

### 6.1 Common Contract (`providers/tts/base.py`)
Every TTS adapter exposes:
```python
synthesize(text, voice=None, language=None, model=None, api_key=None, **kwargs) -> TTSResult
```

| Field on `TTSResult` | Type | Description | Technical Meaning |
|---|---|---|---|
| `provider` | `str` | Which voice vendor ran. | Internal registry key (`cartesia`, `smallest_lightning`, `google_chirp3`, `deepgram_tts`). |
| `model` | `str` | Which voice model version ran. | Vendor model ID or selected voice-model string. |
| `ok` | `bool` | Did audio come back? | `True` if HTTP succeeded and bytes decoded cleanly. |
| `audio_bytes` | `bytes` | The actual playable sound file. | Raw WAV or MP3 bytes passed to `st.audio(...)`. |
| `audio_format` | `str` | File type (`wav` or `mp3`). | Determines MIME type `audio/{audio_format}`. |
| `ttfb_ms` | `float` | **Time to First Byte:** how fast the voice *starts* speaking. | Elapsed ms from POST start until first non-empty `iter_content(4096)` chunk arrives (for streaming endpoints). |
| `total_latency_ms` | `float` | Time until the *entire* audio clip finished downloading. | Elapsed ms until response stream ends. |
| `voice` | `str` | Exact voice ID/character used. | Resolved voice ID (e.g., Cartesia UUID, `meher`, `en-IN-Chirp3-HD-Charon`). |
| `char_count` | `int` | Length of input text. | `len(text)`. |
| `chars_per_sec` | `Optional[float]` | Generation speed (higher = faster). | `len(text) / (total_latency_ms / 1000.0)`. |
| `error` | `str` | Friendly error if synthesis failed. | Missing-key guidance or `{ExceptionType}: {message}`. |
| `raw` | `dict` | Extra synthesis metadata. | e.g., `sample_rate`, `locale`, `content_type`, `ttfb_note`. |

> **Honest Benchmarking Note on TTFB:** Cartesia, Smallest Lightning v3.1, and Deepgram stream raw audio bytes over HTTP (`stream=True`), so `ttfb_ms` reflects true first-audio-chunk latency. Google Cloud Chirp 3 HD REST (`text:synthesize`) returns a single base64-encoded JSON body, so its REST `ttfb_ms` equals `total_latency_ms`.

### 6.2 Provider-by-Provider Comparison

| Provider | File | Default Model (Options) | Default Voice | Env Var | Endpoint & Format | Special Behavior |
|---|---|---|---|---|---|---|
| **Cartesia Sonic 3.6** | `providers/tts/cartesia.py` | `sonic-3.6` (`sonic-3`, `sonic-preview`) | `auto` | `CARTESIA_API_KEY` | `POST https://api.cartesia.ai/tts/bytes` · WAV (`pcm_s16le`, 24 kHz) · Header: `Cartesia-Version: 2026-08-14` | If voice is `"auto"`, performs a **one-time** `GET /voices` lookup, matches language prefix, caches in `_DEFAULT_VOICE_CACHE`, and **re-anchors the timer right before synthesis** so lookup overhead never skews TTFB. |
| **Smallest AI Lightning v3.1** | `providers/tts/smallest_lightning.py` | `lightning_v3.1_pro` (`lightning_v3.1_pro_10_26`) | `meher` (suggested: `meher`, `kaitlyn`, `blake`, `sophie`, `aarav`, `ananya`) | `SMALLEST_API_KEY` | `POST https://api.smallest.ai/waves/v1/tts` · WAV (24 kHz) · Header: `Authorization: Bearer` | Streams audio chunks via `iter_content(4096)` for true TTFB measurement. |
| **Google Cloud Chirp 3 HD** | `providers/tts/google_chirp3.py` | `chirp3-hd` | `Charon` (also `Kore`, `Puck`, `Aoede`, `Fenrir`, `Leda`, `Orus`, `Zephyr`) | `GOOGLE_CLOUD_TTS_API_KEY` (fallback: `GOOGLE_API_KEY`) | `POST https://texttospeech.googleapis.com/v1/text:synthesize?key=...` · Base64 MP3 | Resolves voice via `LOCALE_MAP` (`en→en-IN`, `hi→hi-IN`, `ta→ta-IN`, `gu→gu-IN`, `mr→mr-IN`, `bn→bn-IN`, `ur→ur-IN`, `en-us→en-US`) into `<locale>-Chirp3-HD-<StarName>`. Accepts full voice names directly if `-Chirp3-HD-` is already present. |
| **Deepgram Aura-2** | `providers/tts/deepgram.py` | `aura-2-thalia-en` (also `asteria`, `luna`, `orion`, v1 `aura-*`) | `aura-2-thalia-en` | `DEEPGRAM_API_KEY` | `POST https://api.deepgram.com/v1/speak?model=...` · MP3 · Header: `Authorization: Token` | Streams audio chunks for true TTFB. Best suited for conversational English; Indic/code-mixed voices score lower on pronunciation. |

---

## 7. Metrics, Word Diff & Heuristic Scoring Engine (`providers/metrics.py`)

### 7.1 Text Normalization & Edit Distance
- **Plain English:** Before grading how close a transcript is to what was really said, we ignore harmless differences like capital letters or commas so the score reflects real word mistakes.
- **Technical Specification:**
  - `normalize_text(text)`: lowercases, replaces punctuation **except word chars, whitespace, and Indic Unicode scripts (`\u0900-\u0D7F`, covering Devanagari, Bengali, Gujarati, Tamil, Telugu, Kannada, Malayalam)** with spaces, and collapses whitespace.
  - `_levenshtein(seq_a, seq_b)`: space-optimized dynamic programming edit distance (two rows of length `n+1`) counting substitutions, insertions, and deletions.

### 7.2 Accuracy & Speed Formulas

| Function | Description | Technical Formula | Good Target |
|---|---|---|---|
| `compute_wer(ref, hyp)` | **Word Error Rate:** out of 100 spoken words, how many were wrong, missed, or extra? | $\text{WER (\%)} = \frac{S + D + I}{N_{\text{ref words}}} \times 100$ (rounded to 2 decimals; `None` if ref empty) | Lower is better (0% = perfect) |
| `compute_cer(ref, hyp)` | **Character Error Rate:** same idea, counted letter-by-letter (fairer for compound Indic words). | $\text{CER (\%)} = \frac{S_c + D_c + I_c}{N_{\text{ref chars (no spaces)}}} \times 100$ | Lower is better (0% = perfect) |
| `compute_rtf(latency_ms, duration_s)` | **Real-Time Factor:** if a clip is 10 s long and took 2 s to transcribe, RTF is 0.2× (5× faster than real time). | $\text{RTF} = \frac{\text{latency\_ms} / 1000}{\text{audio\_duration\_s}}$ | `< 1.0` = faster than real time |
| `estimate_wav_duration(bytes)` | Measures length of an uploaded `.wav` file if the vendor doesn't report it. | Uses Python stdlib `wave.open(BytesIO)`: `getnframes() / getframerate()`. | Returns `None` for non-PCM formats |

### 7.3 Word-Level Diff (`word_diff_html`)
- **Plain English:** Shows side-by-side highlights of every word an STT got wrong so non-technical reviewers can *see* errors instantly.
- **Technical Specification:** Uses `difflib.SequenceMatcher` over normalized word lists with HTML escaping (`html.escape`) to prevent injection:
  - **Plain text:** exact match (`equal`).
  - **Red strikethrough (`#FEE2E2`):** deleted or replaced reference word.
  - **Amber highlight (`#FEF3C7`):** substituted hypothesis word.
  - **Green `+word` (`#DCFCE7`):** extra inserted word.

### 7.4 Heuristic LLM Auto-Scorer (`score_llm_response`)
- **Plain English:** Gives an instant 0–100 draft grade (`Pass`, `Partial`, `Fail`) so you can plot LLM quality right after running a benchmark—while still keeping a `manual_result` column so a human reviewer always has the final say.
- **Technical Specification:**
  - Checks `not ok or (not text.strip() and not tool_calls)` → `0 / Fail`. (Notice: if `text` is empty *but* `raw["tool_calls"]` is populated, it is properly graded as a tool call rather than a failure.)
  - Case-specific rules (`_CASE_RULES`):
    - **`tool-001`:** verifies `get_weather` tool call in `raw["tool_calls"]` or `[tool_call] get_weather` text + argument containing `chennai` (`100` both match, `65` function only, `25` missing tool call).
    - **`context-001`:** counts slot retention across 3 mandatory groups (`["5","five"]`, `["8:30","8.30"]`, `["italian"]`) → `round(hits/3 * 100)`.
    - **`intent-001`, `intent-002`, `lang-retention-001`:** base `50`, `+25/+15/-20` for intent keywords (`must_any`), `+25/+10/-10` for code-mixed target-language markers (`lang_tokens`) or native Indic Unicode script match (`[\u0900-\u0D7F]`).
    - **`ack-001`, `ack-002`, `interrupt-001`:** base `50`, `+25/+15/-20` for `must_any`, `+25` if no `avoid_any` phrase appears else `-25`.
    - **Custom prompts (no rule ID):** returns `70 / Partial` with `"Custom prompt — review response manually"`.
  - Final thresholds (clamped to `[0, 100]`): **`>= 80` → `Pass`**, **`50–79` → `Partial`**, **`< 50` → `Fail`**.
  - **Precedence in charts:** whenever a human fills in `manual_result` (`Pass=100`, `Partial=60`, `Fail=15`), it overrides `auto_score` via `combine_first`.

---

## 8. Benchmark Datasets & Illustrative Demo Data

### 8.1 `benchmarks/llm_test_cases.json` (8 Standardized Cases)
| Case ID | Scenario | Language | What It Tests | Technical Criteria |
|---|---|---|---|---|
| `intent-001` | `code_mixed_intent` | Tamil-English | Understands a Tanglish cab booking request without asking the user to switch to English. | Extracts cab-booking intent & replies in Tamil-English mix. |
| `intent-002` | `code_mixed_intent` | Hindi-English | Understands a Hinglish food order ("do plate biryani, jaldi bhej dena"). | Extracts `item=biryani`, `qty=2`, `urgency=fast` in Hindi-English. |
| `lang-retention-001` | `language_retention` | Hindi | Stays in Hindi on a follow-up turn ("Kal ka bhi bata do") instead of drifting to English. | Multi-turn language consistency + temporal reference (`kal` = tomorrow). |
| `ack-001` | `acknowledgement` | English | Recognizes `"hmm"` during an explanation as "keep going", not a new question. | Backchannel handling; continues multi-step explanation. |
| `ack-002` | `acknowledgement` | English | Recognizes `"yeah"` after a yes/no question as a real confirmation. | Distinguishes true confirmation from filler backchannel. |
| `interrupt-001` | `interruption` | English | Stops reading a long forecast immediately when the user interrupts. | Barge-in compliance; narrows answer to tomorrow's temperature only. |
| `context-001` | `context_retention` | English | Updates party size from 4 → 5 while remembering Italian restaurant + 8:30 PM. | Multi-turn slot tracking & partial update. |
| `tool-001` | `tool_calling` | Tamil-English | Calls the external weather lookup function with `"Chennai"` parsed from Tanglish. | Structured function-calling schema (`get_weather(city, date)`); checks `raw.tool_calls`. |

### 8.2 `benchmarks/acknowledgement_test_cases.csv`
A 7-row reference matrix categorizing short voice utterances by conversational intent: `BACKCHANNEL` (`yeah`, `hmm`), `CONFIRMATION` (`yes`), `INTERRUPTION` (`wait`), `CORRECTION` (`no that is wrong`), `NEW_REQUEST` (`explain that again`), and `ACKNOWLEDGEMENT` (`okay`).

### 8.3 `providers/sample_data.py` (`DEMO_SAMPLE` Preview Data)
- **Plain English:** Sample placeholder rows tagged `DEMO_SAMPLE` so stakeholders can preview the white-background charts and layout *even before live API calls are run*. The dashboard shows a yellow warning banner whenever demo data is visible.
- **Technical Specification:** Three factory functions — `demo_llm_df()` (32 rows: 8 cases × 4 LLMs), `demo_stt_df()` (12 rows: 3 languages × 4 STTs), and `demo_tts_df()` (12 rows: 3 languages × 4 TTSs). Every DataFrame carries `source="DEMO_SAMPLE"` and `ok=True`. In **Auto** mode, real rows in `results/*.csv` immediately replace demo data *independently per modality* (STT, LLM, TTS).

---

## 9. White-Background Analytics Charts (All 10 Plots — `ui/charts.py`)

### Visual System (`apply_white_theme`)
Every chart enforces pure white `#FFFFFF` for both `paper_bgcolor` and `plot_bgcolor`, subtle `#F1F5F9` gridlines, `#CBD5E1` axes, `#0F172A` titles, and crisp consistent vendor colors across the entire app:

- **LLMs:** Sarvam 105B `#2563EB` · Gnani Evon 3.5 `#0D9488` · Smallest Electron `#EA580C` · Gemini Text `#7C3AED`
- **STTs:** Gladia Solaria-3 `#DB2777` · Speechmatics Melia 1 `#2563EB` · Smallest AI Pulse `#EA580C` · Deepgram `#0D9488`
- **TTSs:** Cartesia Sonic 3.6 `#7C3AED` · Smallest Lightning v3.1 `#EA580C` · Google Chirp 3 HD `#2563EB` · Deepgram Aura-2 `#0D9488`
- **Pipeline Stages:** STT `#0D9488` · LLM `#2563EB` · TTS `#7C3AED`

### Complete Chart Catalog

| # | Function | Description | Technical Specification |
|---|---|---|---|
| 1 | `llm_latency_score_chart(df)` | Compares **speed** (shorter bar = faster) side-by-side with **quality** (taller bar = better answers) for all 4 LLMs. | `make_subplots(1, 2)`: left = mean `latency_ms` sorted ascending; right = mean quality score (`0–100`) with `manual_result` overriding `auto_score`. |
| 2 | `llm_delta_chart(df, baseline)` | Shows **exact winners vs losers** relative to whichever LLM you pick as baseline. **Green = better than baseline, Red = worse.** | Diverging horizontal bar subplot: `latency_delta_ms = mean_lat - base_lat` (negative colored `#059669` green); `score_delta_pts = mean_score - base_score` (positive colored `#059669` green). Zero-line anchored at `x=0`. |
| 3 | `llm_scenario_heatmap(df)` | Spot strengths & weak spots at a glance (dark blue = strong, yellow/red = needs work). | `go.Heatmap` pivoted `scenario × provider` with numeric annotations, scale `0–100` (`#FEE2E2 → #FEF9C3 → #DBEAFE → #2563EB`). |
| 4 | `llm_radar_chart(df)` | Shows the "shape" of each AI brain — a balanced large polygon means strong everywhere. | `go.Scatterpolar` across all tested scenarios plus a normalized `Speed Index = clamp((1 - mean_lat / (1.15 * max_lat)) * 100, 0, 100)`. |
| 5 | `stt_scatter_chart(df)` | Find the **best Listener**: points in the shaded **bottom-left green zone** are both fast and accurate. | `go.Scatter` (`x=latency_ms`, `y=wer_pct`) grouped by provider, labeled by language, with median-split rectangle highlighting the low-latency / low-WER quadrant. |
| 6 | `stt_wer_by_language_chart(df)` | Shows which Listener handles English vs Hindi-English vs Tamil-English best (shorter = fewer mistakes). | Grouped `go.Bar` of mean `wer_pct` by `language` and `provider`. |
| 7 | `tts_latency_chart(df)` | Compares how fast the voice **starts speaking (blue)** vs finishes generating the **whole clip (gray)**. | Grouped `go.Bar` of mean `ttfb_ms` and mean `total_latency_ms`, sorted ascending by TTFB. |
| 8 | `tts_quality_speed_chart(df)` | Find the voice that is **both natural-sounding and fast** (top-right corner is best). | `go.Scatter` (`x=chars_per_sec`, `y=rating` 1–5) with TTFB in hover tooltip. |
| 9 | `pipeline_waterfall_chart(stt_df, llm_df, tts_df, top_n)` | Reveals the **fastest full voice-agent stack** (total time a caller waits from stopping talking to hearing a reply). | Computes Cartesian product of mean STT latency + mean LLM latency + mean TTS TTFB across all combinations, sorts ascending, plots top `N` (default 10, slider 4–24) as stacked horizontal bars with total ms annotations. |
| 10 | `single_run_breakdown_chart(entries)` | Immediately breaks down the live demo run you just executed into Listening + Thinking + Speaking time. | Stacked horizontal bar per LLM tested in the current **Live Voice Pipeline** turn. |

---

## 10. Interactive Web Dashboard (`app.py`)

### Sidebar Controls
- **Attach / edit keys:** 9 password-masked inputs (plus `Speechmatics Region` selector defaulting to `eu1`). Overrides stay in `st.session_state["api_keys"]` only.
- **Connection pills:** Live green (`●`) or gray (`○`) badges for every LLM, STT, and TTS provider.
- **Analytics data source radio:**
  - `Auto (Live if present, else Demo)` *(default)*
  - `Live logged data only`
  - `Illustrative demo preview`

### The 6 Tabs

| Tab | Description | Technical Execution |
|---|---|---|
| **Analytics** | Executive summary: 4 KPI cards, baseline difference selector, all 9 benchmark plots, and exportable summary table. | Filters `ok == True`, computes KPIs (Fastest LLM, Highest Quality LLM, Lowest WER STT, Lowest TTFB TTS), renders `ui.charts.*`, aggregates LLM stats (runs, mean ms, p95 ms, mean score, mean tokens). |
| **Live Voice Pipeline** | End-to-end live demo: speak/upload once → transcribe → watch all 4 LLMs answer the *exact same* words → hear replies out loud. | Uses `optional_audio_input` or `file_uploader` (or direct typed text override), calls selected STT, fans out `messages` sequentially to selected LLMs, synthesizes each reply via selected TTS, logs to `pipeline_log.csv`, and plots `single_run_breakdown_chart`. |
| **STT Lab** | Head-to-head Listener accuracy test with color-coded mistake highlighting. | Calls all selected STTs (with per-provider model dropdowns), computes `WER`, `CER`, `RTF`, displays `word_diff_html` inside bordered cards, appends to `stt_benchmark_log.csv`. |
| **LLM Lab** | Either run the full 8-question standard quiz or compare all 4 Brains on any custom prompt. | Full Suite loops `cases × providers` with live `st.progress`, passes `tools` when present, runs `score_llm_response`, plots inline latency/score & heatmap, logs to `llm_benchmark_log.csv`. Single Prompt mode shows side-by-side response cards and logs as `case_id="custom"`. |
| **TTS Lab** | Listen to all 4 voices reading the exact same multilingual phrase side-by-side. | Synthesizes across selected TTS engines with custom voice input fields & locale hint, embeds `st.audio` players, shows TTFB/total/chars-per-sec and naturalness slider, appends to `tts_benchmark_log.csv`. |
| **Logs & Export** | Inspect, download as Excel-friendly CSV, or clear saved runs. | Switches across `llm_benchmark_log.csv`, `stt_benchmark_log.csv`, `tts_benchmark_log.csv`, and `pipeline_log.csv` with `st.download_button` and unlink-to-clear. |
| **Documentation** | Browse this full plain-English & technical guide directly inside the app. | Reads `DOCUMENTATION.md` live from disk, provides section jump dropdown, live text search, `.md` download, and an inline white-BG architecture flow diagram. |

### Version Compatibility Helpers in `app.py`
To work smoothly across both older Anaconda Streamlit installations (`<1.40`) and modern Streamlit (`1.50+`):
- Uses `use_container_width=True` on all `st.dataframe` and `st.plotly_chart` calls (avoiding `width="stretch"` `TypeError` on older Streamlit builds).
- `optional_audio_input(label, key)` detects whether `st.audio_input` exists; falls back cleanly to a caption + file uploader on Streamlit `<1.40`.
- `card_container()` wraps `st.container(border=True)` with a `TypeError` fallback to `st.container()`.

---

## 11. Command-Line Benchmark Runner (`test_llms.py`)

### Plain English
A fast, headless script you run in the terminal to benchmark all 4 AI brains against the standard 8-question quiz—no browser needed. Results go directly into the exact same log file that feeds the dashboard charts.

### Technical Usage & Flags
```bash
python3 test_llms.py                             # run every provider with a key configured
python3 test_llms.py --providers sarvam gnani    # restrict to specific providers
python3 test_llms.py --cases intent-001 tool-001 # restrict to specific test case IDs
python3 test_llms.py --dry-run                   # print plan without calling any API
```
- Uses `providers.env.load_env_file()` and `provider_configured()` so missing keys are automatically skipped without throwing exceptions.
- Prints `[OK ]` / `[FAIL]`, case ID, provider, latency (`ms`), heuristic score (`0–100`), and a 72-character preview.
- Appends every row (including failures) to `results/llm_benchmark_log.csv`.

---

## 12. CSV Log Schemas (`results/`)

| File | Exact Columns |
|---|---|
| `stt_benchmark_log.csv` | `timestamp`, `provider`, `model`, `language`, `ok`, `latency_ms`, `wer_pct`, `cer_pct`, `rtf`, `confidence`, `detected_language`, `reference`, `transcript`, `error`, `source` |
| `llm_benchmark_log.csv` *(from `app.py`)* | `timestamp`, `case_id`, `scenario`, `language`, `provider`, `model`, `ok`, `latency_ms`, `prompt_tokens`, `completion_tokens`, `total_tokens`, `auto_score`, `auto_label`, `score_reason`, `error`, `response_text`, `expected_behaviour`, `manual_result`, `source` |
| `llm_benchmark_log.csv` *(from `test_llms.py`)* | `timestamp`, `case_id`, `scenario`, `language`, `provider`, `model`, `ok`, `latency_ms`, `prompt_tokens`, `completion_tokens`, `total_tokens`, `auto_score`, `auto_label`, `error`, `response_text`, `expected_behaviour`, `manual_result` |
| `tts_benchmark_log.csv` | `timestamp`, `provider`, `model`, `language`, `voice`, `ok`, `ttfb_ms`, `total_latency_ms`, `chars_per_sec`, `char_count`, `rating`, `text`, `error`, `source` |
| `pipeline_log.csv` | `timestamp`, `stt_provider`, `stt_ms`, `llm_provider`, `llm_ms`, `tts_provider`, `tts_ttfb_ms`, `total_ms`, `transcript`, `response` |

*(Note: When `test_llms.py` creates `llm_benchmark_log.csv` first and `app.py` appends later—or vice versa—be aware of the minor extra columns `score_reason`/`source` in `app.py`. If you mix both writers on one file, Pandas still reads it cleanly if cleared between schema versions.)*

---

## 13. Plain-English ↔ Technical Glossary

| Term | Plain-English Meaning | Technical Meaning |
|---|---|---|
| **STT (ASR)** | "The Listener" — turns speech into text. | Speech-to-Text / Automatic Speech Recognition. |
| **LLM** | "The Brain" — understands intent and writes the reply. | Large Language Model (`/v1/chat/completions`). |
| **TTS** | "The Speaker" — reads text out loud as natural audio. | Text-to-Speech synthesis. |
| **Code-Mixing** | Mixing two languages in one sentence (e.g. Tanglish, Hinglish). | Intra-sentential multilingual switching (`"Enakku cab book pannunga"`). |
| **WER** | % of spoken words transcribed wrong. Lower is better. | Word Error Rate = $(S + D + I) / N_{\text{ref words}} \times 100$. |
| **CER** | % of characters transcribed wrong. Better for Indic scripts. | Character Error Rate over whitespace-stripped normalized text. |
| **RTF** | Speed ratio vs clip length (`0.2×` = 5× faster than speaking). | Real-Time Factor = processing seconds ÷ audio duration seconds. |
| **TTFB** | Wait time until you hear the **first** sound. | Time to First Byte measured on chunked HTTP response streaming. |
| **p95 Latency** | Worst-case typical wait (95 out of 100 calls are faster). | 95th percentile of `latency_ms` distribution. |
| **Tokens** | Word-pieces sent/received; determines speed and billing cost. | Subword tokens counted in `usage.{prompt,completion,total}_tokens`. |
| **Backchannel** | Short listening sounds (`"hmm"`, `"yeah"`) that mean "keep going". | Non-turn-taking acknowledgement distinct from `CONFIRMATION` or `INTERRUPTION`. |
| **Tool Calling** | Asking the AI to trigger a real action (e.g. check live weather). | Structured JSON function call emitted in `message.tool_calls`. |
| **Baseline Diff** | "How much faster or better is Model B compared to Model A?" | Diverging delta: $\Delta = \text{metric}_{\text{model}} - \text{metric}_{\text{baseline}}$. |
| **Heuristic Score** | Automated draft grade based on rules/keywords (human can override). | Rule-based 0–100 evaluator (`score_llm_response`). |
| **REST vs WebSocket** | REST sends one request and waits; WebSocket keeps a live two-way line open. | Stateless HTTP `POST`/`GET` vs persistent full-duplex `wss://` streaming. |
| **Environment Variable** | Secret setting stored outside code so it never leaks. | Key-value pair in `.env` or OS process environment (`os.environ`). |

---

## 14. Running, Troubleshooting & Known Caveats

### Quick Start
```bash
# 1. Create private key file (never commit .env)
cp .env.example .env

# 2. Run live LLM benchmark (32 calls: 4 LLMs x 8 cases)
python3 test_llms.py

# 3. Launch white-background interactive dashboard
streamlit run app.py
```

### Troubleshooting
- **`TypeError: 'stretch' has type str, but expected one of: int`:** Already fixed by using `use_container_width=True`. If using Anaconda Python 3.12 (`<1.40`), file uploads work normally; for browser microphone recording (`st.audio_input`), launch with Python 3.13's Streamlit 1.50+:
  ```bash
  /Library/Frameworks/Python.framework/Versions/3.13/bin/streamlit run app.py
  ```
- **Google Cloud Chirp 3 HD returns HTTP 403 / API disabled:** Ensure **Cloud Text-to-Speech API** and **Billing** are enabled in Google Cloud Console for the project owning `GOOGLE_CLOUD_TTS_API_KEY`. A plain Google AI Studio `GEMINI_API_KEY` is separate and normally does not have Cloud TTS enabled.
- **Gladia `solaria-3` struggles on Tamil/Hindi audio:** Expected — Gladia `solaria-3` targets EN/FR/DE/ES/IT. Select **`solaria-1`** in the STT Lab dropdown for Indic / code-switching clips.
- **Deepgram `flux-general-multi` asks for `websockets`:** Flux is a v2 streaming WebSocket model. Run `pip install websockets` to test it on uploaded PCM 16 kHz audio, or use `nova-3` for instant REST batch mode.
- **TTS Lab rating slider note:** In `app.py`, the naturalness slider value is stored in `st.session_state[f"last_tts_{p}"]`, while the CSV append logs a default `rating=4` on `ok` synthesis. Update the logged row or review manually in CSV when collecting final human MOS ratings.
- **Pandas `FutureWarning` on `combine_first`:** Harmless warning emitted when `manual_result` is entirely empty in newly logged CSVs; does not affect chart values or calculations.
