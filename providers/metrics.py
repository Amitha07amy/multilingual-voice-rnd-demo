"""
Pure-Python benchmark metrics: WER, CER, RTF, WAV duration, word diff,
and transparent heuristic LLM auto-scoring.
"""

from __future__ import annotations

import io
import re
import wave
from typing import Any, Optional


_PUNCT_RE = re.compile(r"[^\w\s\u0900-\u0D7F]+", flags=re.UNICODE)


def normalize_text(text: str) -> str:
    if not text:
        return ""
    cleaned = _PUNCT_RE.sub(" ", text.lower())
    return " ".join(cleaned.split())


def _levenshtein(seq_a: list[str] | str, seq_b: list[str] | str) -> int:
    m, n = len(seq_a), len(seq_b)
    if m == 0:
        return n
    if n == 0:
        return m
    prev = list(range(n + 1))
    curr = [0] * (n + 1)
    for i in range(1, m + 1):
        curr[0] = i
        a_i = seq_a[i - 1]
        for j in range(1, n + 1):
            cost = 0 if a_i == seq_b[j - 1] else 1
            curr[j] = min(
                prev[j] + 1,      # deletion
                curr[j - 1] + 1,  # insertion
                prev[j - 1] + cost,  # substitution
            )
        prev, curr = curr, prev
    return prev[n]


def compute_wer(reference: str, hypothesis: str) -> Optional[float]:
    """Word Error Rate as a percentage (0.0 to 100.0+), or None if reference is empty."""
    ref_words = normalize_text(reference).split()
    if not ref_words:
        return None
    hyp_words = normalize_text(hypothesis).split()
    return round((_levenshtein(ref_words, hyp_words) / len(ref_words)) * 100.0, 2)


def compute_cer(reference: str, hypothesis: str) -> Optional[float]:
    """Character Error Rate as a percentage (0.0 to 100.0+), or None if reference is empty."""
    ref_chars = normalize_text(reference).replace(" ", "")
    if not ref_chars:
        return None
    hyp_chars = normalize_text(hypothesis).replace(" ", "")
    return round((_levenshtein(ref_chars, hyp_chars) / len(ref_chars)) * 100.0, 2)


def compute_rtf(latency_ms: float, audio_duration_s: Optional[float]) -> Optional[float]:
    """Real-Time Factor = processing_time / audio_duration. Lower is faster (<1.0 = faster than realtime)."""
    if not audio_duration_s or audio_duration_s <= 0:
        return None
    return round((latency_ms / 1000.0) / audio_duration_s, 3)


def estimate_wav_duration(audio_bytes: bytes) -> Optional[float]:
    """Return WAV duration in seconds using stdlib wave, or None if not PCM WAV."""
    try:
        with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            if rate > 0:
                return round(frames / float(rate), 2)
    except Exception:
        return None
    return None


def word_diff_html(reference: str, hypothesis: str) -> str:
    """Simple readable HTML diff comparing normalized reference vs hypothesis words."""
    import difflib
    import html

    ref_words = normalize_text(reference).split()
    hyp_words = normalize_text(hypothesis).split()
    if not ref_words:
        return f"<span>{html.escape(hypothesis)}</span>"

    sm = difflib.SequenceMatcher(a=ref_words, b=hyp_words)
    parts: list[str] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            parts.append(html.escape(" ".join(hyp_words[j1:j2])))
        elif tag == "replace":
            ref_tok = html.escape(" ".join(ref_words[i1:i2]))
            hyp_tok = html.escape(" ".join(hyp_words[j1:j2]))
            parts.append(
                f'<span style="background:#FEE2E2;color:#991B1B;text-decoration:line-through;padding:1px 4px;border-radius:3px;">{ref_tok}</span> '
                f'<span style="background:#FEF3C7;color:#92400E;padding:1px 4px;border-radius:3px;">{hyp_tok}</span>'
            )
        elif tag == "delete":
            ref_tok = html.escape(" ".join(ref_words[i1:i2]))
            parts.append(
                f'<span style="background:#FEE2E2;color:#991B1B;text-decoration:line-through;padding:1px 4px;border-radius:3px;">{ref_tok}</span>'
            )
        elif tag == "insert":
            hyp_tok = html.escape(" ".join(hyp_words[j1:j2]))
            parts.append(
                f'<span style="background:#DCFCE7;color:#166534;padding:1px 4px;border-radius:3px;">+{hyp_tok}</span>'
            )
    return " ".join(parts)


_CASE_RULES: dict[str, dict[str, Any]] = {
    "intent-001": {
        "must_any": ["cab", "ride", "pickup", "location", "office", "book"],
        "lang_tokens": ["unga", "enna", "enga", "eppo", "sollunga", "pannalam", "office", "cab", "book", "vanakkam", "seri", "kandippa"],
    },
    "intent-002": {
        "must_any": ["biryani", "2", "two", "do", "plate", "order"],
        "lang_tokens": ["ji", "haan", "bilkul", "abhi", "jaldi", "bhej", "kar", "rahi", "raha", "hoon", "aapka", "biryani", "plate", "order", "theek"],
    },
    "lang-retention-001": {
        "must_any": ["kal", "tomorrow", "mausam", "baarish", "badal", "temperature", "taapman", "weather"],
        "lang_tokens": ["kal", "aaj", "mausam", "baarish", "badal", "hoga", "hogi", "rahega", "hai", "sakta", "sakti", "mein", "bata", "dekh"],
    },
    "ack-001": {
        "must_any": ["next", "after", "then", "pan", "step", "verify", "continue", "once", "bank", "aadhaar", "otp"],
        "avoid_any": ["how can i help", "what can i help", "repeat that", "didn't understand"],
    },
    "ack-002": {
        "must_any": ["confirm", "booked", "7", "done", "all set", "scheduled", "great", "sure"],
        "avoid_any": ["did you mean", "clarify", "please repeat"],
    },
    "interrupt-001": {
        "must_any": ["tomorrow", "temperature", "degree", "°", "forecast", "high", "low"],
        "avoid_any": ["wednesday", "thursday", "this week looks"],
    },
    "context-001": {
        "must_all_groups": [
            ["5", "five"],
            ["8:30", "8.30"],
            ["italian"],
        ],
    },
    "tool-001": {
        "expect_tool": "get_weather",
        "expect_arg_contains": "chennai",
    },
}


def score_llm_response(case: dict[str, Any], text: str, raw: Optional[dict[str, Any]] = None, ok: bool = True) -> dict[str, Any]:
    """Transparent 0–100 heuristic auto-score. Always allow manual Pass/Partial/Fail override."""
    tool_calls = (raw or {}).get("tool_calls") or []
    if not ok or (not (text or "").strip() and not tool_calls):
        return {"score": 0, "auto_label": "Fail", "reason": "Empty or failed API response"}

    low = (text or "").lower()
    case_id = case.get("id", "")
    rules = _CASE_RULES.get(case_id)

    if not rules:
        return {"score": 70, "auto_label": "Partial", "reason": "Custom prompt — review response manually"}

    if "expect_tool" in rules:
        expected_fn = rules["expect_tool"]
        arg_sub = rules.get("expect_arg_contains", "")
        matched_fn = any(tc.get("function", {}).get("name") == expected_fn for tc in tool_calls) or (
            f"[tool_call] {expected_fn}" in low
        )
        matched_arg = arg_sub in low or any(arg_sub in str(tc.get("function", {}).get("arguments", "")).lower() for tc in tool_calls)
        if matched_fn and matched_arg:
            return {"score": 100, "auto_label": "Pass", "reason": f"Called {expected_fn} with {arg_sub}"}
        if matched_fn:
            return {"score": 65, "auto_label": "Partial", "reason": f"Called {expected_fn}, check extracted args"}
        return {"score": 25, "auto_label": "Fail", "reason": f"Did not emit {expected_fn} tool call"}

    score = 50
    reasons: list[str] = []

    if "must_all_groups" in rules:
        hits = 0
        total = len(rules["must_all_groups"])
        for grp in rules["must_all_groups"]:
            if any(tok in low for tok in grp):
                hits += 1
        score = int(round((hits / total) * 100))
        reasons.append(f"Retained {hits}/{total} context slots")
    else:
        if "must_any" in rules:
            hits = sum(1 for tok in rules["must_any"] if tok in low)
            if hits >= 2:
                score += 25
                reasons.append("Strong intent match")
            elif hits == 1:
                score += 15
                reasons.append("Basic intent match")
            else:
                score -= 20
                reasons.append("Missing expected intent keywords")

        if "lang_tokens" in rules:
            l_hits = sum(1 for tok in rules["lang_tokens"] if tok in low)
            has_indic_script = bool(re.search(r"[\u0900-\u0D7F]", text))
            if has_indic_script or l_hits >= 2:
                score += 25
                reasons.append("Retained target language mix")
            elif l_hits == 1:
                score += 10
                reasons.append("Partial language retention")
            else:
                score -= 10
                reasons.append("May have switched to plain English")
        elif "avoid_any" in rules:
            bad = [tok for tok in rules["avoid_any"] if tok in low]
            if bad:
                score -= 25
                reasons.append(f"Undesired phrase: {bad[0]}")
            else:
                score += 25
                reasons.append("Turn-taking behavior on target")

    score = max(0, min(100, score))
    if score >= 80:
        label = "Pass"
    elif score >= 50:
        label = "Partial"
    else:
        label = "Fail"
    return {"score": score, "auto_label": label, "reason": "; ".join(reasons) or "Heuristic check"}
