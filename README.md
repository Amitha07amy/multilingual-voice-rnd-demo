# Multilingual Voice R&D Demo (starter)

This is a provider-neutral Python starter for comparing STT, TTS and LLM providers.
It does not pretend to contain working vendor integrations. Add each provider using its current official SDK/API documentation and API key.

## Run
```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
streamlit run app.py
```

## Modules
- STT: upload audio, select provider label, record manual result/latency.
- TTS: enter text, choose provider label, record audio output/latency.
- LLM: test prompts and conversational acknowledgement cases.
- Benchmark CSV: save comparable measurements.

## LLM testing (implemented)

The LLM layer now has real, working adapters - not placeholders - for
Gnani Evon 3.5, Sarvam 105B, Smallest Electron, and Gemini's text API.
Gemini **Live** (real-time audio) is intentionally kept separate, since
it's an end-to-end audio experiment and not a fair comparison against the
other three text-only models.

1. `cp .env.example .env` and fill in whichever API key(s) you currently have
   (`GNANI_API_KEY`, `SARVAM_API_KEY`, `SMALLEST_API_KEY`, `GEMINI_API_KEY`).
   You don't need all four - the test runner only calls providers it finds
   a key for.
2. `pip install -r requirements.txt`
3. Review/extend `benchmarks/llm_test_cases.json` - it currently has one or
   two cases per scenario (code-mixed intent, language retention,
   acknowledgement, interruption, context retention, tool calling) in
   Tamil-English and Hindi-English.
4. Run `python test_llms.py` (or `python test_llms.py --dry-run` first to
   see the plan without spending any API credits). Results, including
   failures, are appended to `results/llm_benchmark_log.csv`.
5. Open that CSV and fill in the `manual_result` column (Pass/Partial/Fail)
   yourself by reading `response_text` against `expected_behaviour` - the
   script logs what happened, it doesn't grade it.
6. The Streamlit LLM tab also has a "Call the live API now" checkbox if you'd
   rather test one prompt at a time interactively instead of the whole set.

## Next integration work
1. Implement STT and TTS adapters in `providers/stt/` and `providers/tts/`
   the same way the LLM ones are done (`providers/llm/`) - see
   `providers/README.md` for the contract.
2. Keep API keys in `.env`, never in source control.
3. Pin model IDs and API versions.
4. Add true streaming adapters using the provider's documented WebSocket/WebRTC/HTTP streaming interface.
5. Use the same labelled audio and prompt sets for every provider.
