#!/usr/bin/env python3
"""
Run the LLM test-case set (benchmarks/llm_test_cases.json) across whichever
providers you currently have API keys for, and log every result to
results/llm_benchmark_log.csv (read directly by the Streamlit dashboard).

Usage:
    python test_llms.py                           # run every provider with a key set
    python test_llms.py --providers sarvam gnani  # just these two
    python test_llms.py --cases intent-001 ack-001
    python test_llms.py --dry-run                 # print plan, call nothing
"""

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from providers.env import load_env_file, provider_configured
from providers.llm import REGISTRY
from providers.metrics import score_llm_response

load_env_file()

ROOT = Path(__file__).parent
CASES_PATH = ROOT / "benchmarks" / "llm_test_cases.json"
RESULTS_DIR = ROOT / "results"
CSV_PATH = RESULTS_DIR / "llm_benchmark_log.csv"

CSV_FIELDS = [
    "timestamp", "case_id", "scenario", "language", "provider", "model",
    "ok", "latency_ms", "prompt_tokens", "completion_tokens", "total_tokens",
    "auto_score", "auto_label", "score_reason", "error", "response_text",
    "expected_behaviour", "manual_result", "source",
]


def load_cases():
    with open(CASES_PATH, encoding="utf-8") as f:
        return json.load(f)


def available_providers():
    return [name for name in REGISTRY if provider_configured(name)]


def log_row(row: dict):
    RESULTS_DIR.mkdir(exist_ok=True)
    is_new = not CSV_PATH.exists()
    with open(CSV_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def run(providers, case_ids, dry_run):
    cases = load_cases()
    if case_ids:
        cases = [c for c in cases if c["id"] in case_ids]

    if not providers:
        print("No providers have an API key set in your environment / .env file.")
        print("Set one or more of SARVAM_API_KEY, GNANI_API_KEY, SMALLEST_API_KEY, GEMINI_API_KEY")
        print("in .env (copy .env.example first), then re-run.")
        return

    print(f"Providers: {providers}")
    print(f"Cases:     {[c['id'] for c in cases]}")
    if dry_run:
        print("\n--dry-run: not calling any API. Above is exactly what would run.")
        return

    for case in cases:
        for provider_name in providers:
            adapter = REGISTRY[provider_name]
            kwargs = {}
            if "tools" in case:
                kwargs["tools"] = case["tools"]
            result = adapter.generate(case["messages"], **kwargs)
            scored = score_llm_response(case, result.text, result.raw, ok=result.ok)

            status = "OK " if result.ok else "FAIL"
            preview = (result.text or result.error)[:72].replace("\n", " ")
            print(
                f"[{status}] {case['id']:<18} {provider_name:<18} "
                f"{result.latency_ms:7.0f} ms  score={scored['score']:3d}  {preview}"
            )

            log_row({
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "case_id": case["id"],
                "scenario": case["scenario"],
                "language": case.get("language", ""),
                "provider": result.provider,
                "model": result.model,
                "ok": result.ok,
                "latency_ms": round(result.latency_ms, 1),
                "prompt_tokens": result.prompt_tokens,
                "completion_tokens": result.completion_tokens,
                "total_tokens": result.total_tokens,
                "auto_score": scored["score"],
                "auto_label": scored["auto_label"],
                "score_reason": scored["reason"],
                "error": result.error,
                "response_text": result.text,
                "expected_behaviour": case.get("expected_behaviour", ""),
                "manual_result": "",
                "source": "LIVE",
            })

    print(f"\nLogged to {CSV_PATH}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--providers",
        nargs="*",
        choices=list(REGISTRY.keys()),
        help="Limit to these providers (default: every provider with a key set)",
    )
    parser.add_argument("--cases", nargs="*", help="Limit to these case ids (default: all cases)")
    parser.add_argument("--dry-run", action="store_true", help="Show the plan, call nothing")
    args = parser.parse_args()

    providers = args.providers if args.providers else available_providers()
    run(providers, args.cases, args.dry_run)


if __name__ == "__main__":
    sys.exit(main())
