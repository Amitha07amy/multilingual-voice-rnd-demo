"""
Illustrative demo datasets used ONLY when the user has not run live API tests
yet (or explicitly selects "Illustrative Demo Preview" in the sidebar).

Every row returned here is tagged with source="DEMO_SAMPLE" and the UI displays
a clear banner stating that these numbers are placeholder preview data for
demonstrating the analytics plots until live API keys are attached.
"""

from __future__ import annotations

import pandas as pd


def demo_llm_df() -> pd.DataFrame:
    rows = [
        # Sarvam 105B Conversations (strong Indic/code-mixed retention, moderate latency)
        ("intent-001", "code_mixed_intent", "Tamil-English", "sarvam", "sarvam-105b-conversations", True, 640, 92, 58, 150, 94, "Pass"),
        ("intent-002", "code_mixed_intent", "Hindi-English", "sarvam", "sarvam-105b-conversations", True, 610, 95, 54, 149, 96, "Pass"),
        ("lang-retention-001", "language_retention", "Hindi", "sarvam", "sarvam-105b-conversations", True, 590, 128, 49, 177, 97, "Pass"),
        ("ack-001", "acknowledgement", "English", "sarvam", "sarvam-105b-conversations", True, 560, 118, 42, 160, 82, "Pass"),
        ("ack-002", "acknowledgement", "English", "sarvam", "sarvam-105b-conversations", True, 540, 84, 34, 118, 88, "Pass"),
        ("interrupt-001", "interruption", "English", "sarvam", "sarvam-105b-conversations", True, 575, 96, 38, 134, 86, "Pass"),
        ("context-001", "context_retention", "English", "sarvam", "sarvam-105b-conversations", True, 625, 134, 46, 180, 92, "Pass"),
        ("tool-001", "tool_calling", "Tamil-English", "sarvam", "sarvam-105b-conversations", True, 680, 172, 41, 213, 90, "Pass"),
        # Gnani Evon 3.5 (balanced Indic + fast voice-agent response)
        ("intent-001", "code_mixed_intent", "Tamil-English", "gnani", "evon-v3.5", True, 490, 92, 48, 140, 89, "Pass"),
        ("intent-002", "code_mixed_intent", "Hindi-English", "gnani", "evon-v3.5", True, 470, 95, 45, 140, 92, "Pass"),
        ("lang-retention-001", "language_retention", "Hindi", "gnani", "evon-v3.5", True, 455, 128, 42, 170, 91, "Pass"),
        ("ack-001", "acknowledgement", "English", "gnani", "evon-v3.5", True, 430, 118, 36, 154, 86, "Pass"),
        ("ack-002", "acknowledgement", "English", "gnani", "evon-v3.5", True, 420, 84, 29, 113, 90, "Pass"),
        ("interrupt-001", "interruption", "English", "gnani", "evon-v3.5", True, 445, 96, 32, 128, 84, "Pass"),
        ("context-001", "context_retention", "English", "gnani", "evon-v3.5", True, 480, 134, 40, 174, 85, "Pass"),
        ("tool-001", "tool_calling", "Tamil-English", "gnani", "evon-v3.5", True, 515, 172, 36, 208, 78, "Partial"),
        # Smallest Electron (ultra-low latency)
        ("intent-001", "code_mixed_intent", "Tamil-English", "smallest_electron", "electron", True, 295, 92, 42, 134, 74, "Partial"),
        ("intent-002", "code_mixed_intent", "Hindi-English", "smallest_electron", "electron", True, 280, 95, 40, 135, 81, "Pass"),
        ("lang-retention-001", "language_retention", "Hindi", "smallest_electron", "electron", True, 275, 128, 39, 167, 79, "Partial"),
        ("ack-001", "acknowledgement", "English", "smallest_electron", "electron", True, 250, 118, 30, 148, 88, "Pass"),
        ("ack-002", "acknowledgement", "English", "smallest_electron", "electron", True, 245, 84, 24, 108, 91, "Pass"),
        ("interrupt-001", "interruption", "English", "smallest_electron", "electron", True, 260, 96, 28, 124, 87, "Pass"),
        ("context-001", "context_retention", "English", "smallest_electron", "electron", True, 290, 134, 35, 169, 76, "Partial"),
        ("tool-001", "tool_calling", "Tamil-English", "smallest_electron", "electron", True, 310, 172, 32, 204, 72, "Partial"),
        # Gemini Text (strong tool calling & reasoning, slightly higher latency variance)
        ("intent-001", "code_mixed_intent", "Tamil-English", "gemini_text", "gemini-2.5-flash", True, 760, 92, 52, 144, 92, "Pass"),
        ("intent-002", "code_mixed_intent", "Hindi-English", "gemini_text", "gemini-2.5-flash", True, 730, 95, 50, 145, 93, "Pass"),
        ("lang-retention-001", "language_retention", "Hindi", "gemini_text", "gemini-2.5-flash", True, 710, 128, 46, 174, 90, "Pass"),
        ("ack-001", "acknowledgement", "English", "gemini_text", "gemini-2.5-flash", True, 670, 118, 35, 153, 91, "Pass"),
        ("ack-002", "acknowledgement", "English", "gemini_text", "gemini-2.5-flash", True, 650, 84, 28, 112, 94, "Pass"),
        ("interrupt-001", "interruption", "English", "gemini_text", "gemini-2.5-flash", True, 690, 96, 30, 126, 95, "Pass"),
        ("context-001", "context_retention", "English", "gemini_text", "gemini-2.5-flash", True, 745, 134, 41, 175, 96, "Pass"),
        ("tool-001", "tool_calling", "Tamil-English", "gemini_text", "gemini-2.5-flash", True, 790, 172, 34, 206, 98, "Pass"),
    ]
    cols = [
        "case_id", "scenario", "language", "provider", "model", "ok",
        "latency_ms", "prompt_tokens", "completion_tokens", "total_tokens",
        "auto_score", "manual_result",
    ]
    df = pd.DataFrame(rows, columns=cols)
    df["source"] = "DEMO_SAMPLE"
    return df


def demo_stt_df() -> pd.DataFrame:
    rows = [
        # Gladia Solaria-3 (note: Solaria-3 specializes in EN/FR/DE/ES/IT; sample shows realistic contrast)
        ("gladia", "solaria-3", "English", 980, 6.2, 2.8, 0.24, 0.96),
        ("gladia", "solaria-3", "Tamil-English", 1120, 18.4, 10.6, 0.29, 0.78),
        ("gladia", "solaria-3", "Hindi-English", 1090, 16.2, 9.4, 0.28, 0.81),
        # Speechmatics Melia 1
        ("speechmatics", "melia-1", "English", 1240, 5.4, 2.3, 0.30, 0.95),
        ("speechmatics", "melia-1", "Tamil-English", 1360, 11.2, 6.1, 0.33, 0.88),
        ("speechmatics", "melia-1", "Hindi-English", 1310, 9.8, 5.2, 0.32, 0.90),
        # Smallest AI Pulse
        ("smallest_pulse", "pulse", "English", 390, 6.5, 2.9, 0.11, 0.94),
        ("smallest_pulse", "pulse", "Tamil-English", 420, 10.4, 5.6, 0.12, 0.89),
        ("smallest_pulse", "pulse", "Hindi-English", 405, 8.9, 4.7, 0.11, 0.91),
        # Deepgram Nova-3 / Flux
        ("deepgram_stt", "nova-3", "English", 340, 4.9, 2.1, 0.09, 0.97),
        ("deepgram_stt", "nova-3", "Tamil-English", 375, 12.1, 6.8, 0.10, 0.86),
        ("deepgram_stt", "nova-3", "Hindi-English", 360, 10.3, 5.5, 0.10, 0.88),
    ]
    df = pd.DataFrame(
        rows,
        columns=["provider", "model", "language", "latency_ms", "wer_pct", "cer_pct", "rtf", "confidence"],
    )
    df["ok"] = True
    df["source"] = "DEMO_SAMPLE"
    return df


def demo_tts_df() -> pd.DataFrame:
    rows = [
        ("cartesia", "sonic-3.6", "English", 115, 420, 4.6, 178),
        ("cartesia", "sonic-3.6", "Hindi-English", 128, 465, 4.4, 165),
        ("cartesia", "sonic-3.6", "Tamil-English", 135, 490, 4.1, 158),
        ("smallest_lightning", "lightning_v3.1_pro", "English", 95, 340, 4.3, 215),
        ("smallest_lightning", "lightning_v3.1_pro", "Hindi-English", 108, 375, 4.5, 202),
        ("smallest_lightning", "lightning_v3.1_pro", "Tamil-English", 112, 395, 4.2, 194),
        ("google_chirp3", "chirp3-hd", "English", 380, 620, 4.7, 130),
        ("google_chirp3", "chirp3-hd", "Hindi-English", 410, 670, 4.6, 122),
        ("google_chirp3", "chirp3-hd", "Tamil-English", 425, 695, 4.5, 118),
        ("deepgram_tts", "aura-2-thalia-en", "English", 145, 410, 4.2, 185),
        ("deepgram_tts", "aura-2-thalia-en", "Hindi-English", 160, 455, 3.1, 168),
        ("deepgram_tts", "aura-2-thalia-en", "Tamil-English", 168, 475, 2.8, 161),
    ]
    df = pd.DataFrame(
        rows,
        columns=["provider", "model", "language", "ttfb_ms", "total_latency_ms", "rating", "chars_per_sec"],
    )
    df["ok"] = True
    df["source"] = "DEMO_SAMPLE"
    return df
