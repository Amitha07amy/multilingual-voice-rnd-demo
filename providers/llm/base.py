"""
Common contract every LLM adapter in this folder follows.

Every adapter exposes:
    generate(messages, model=None, api_key=None, **kwargs) -> LLMResult

Uses plain `requests` against each vendor's documented REST endpoint so it
works cleanly with zero extra SDK installs (and captures tool_calls as well
as text content).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import time
from typing import Any, Optional

import requests


@dataclass
class LLMResult:
    provider: str
    model: str
    ok: bool
    text: str = ""
    latency_ms: float = 0.0
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    error: str = ""
    raw: dict[str, Any] = field(default_factory=dict)


def _format_tool_calls(tool_calls: list[dict[str, Any]]) -> str:
    parts = []
    for tc in tool_calls:
        fn = tc.get("function", {})
        name = fn.get("name", "unknown")
        args = fn.get("arguments", "{}")
        parts.append(f"[TOOL_CALL] {name}({args})")
    return "\n".join(parts)


def post_chat_completion(
    *,
    provider: str,
    model: str,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout: int = 60,
) -> LLMResult:
    """POST an OpenAI-compatible chat completion request and normalize into LLMResult."""
    start = time.monotonic()
    try:
        r = requests.post(url, json=payload, headers=headers, timeout=timeout)
        latency_ms = (time.monotonic() - start) * 1000
        if not r.ok:
            snippet = r.text[:400].replace("\n", " ")
            return LLMResult(
                provider=provider,
                model=model,
                ok=False,
                latency_ms=latency_ms,
                error=f"HTTP {r.status_code}: {snippet}",
            )
        data = r.json()
        choices = data.get("choices") or []
        if not choices:
            return LLMResult(
                provider=provider,
                model=model,
                ok=False,
                latency_ms=latency_ms,
                error=f"Empty choices in response: {json.dumps(data)[:300]}",
            )
        choice = choices[0]
        message = choice.get("message") or {}
        tool_calls = message.get("tool_calls") or []
        content = message.get("content") or ""
        if isinstance(content, list):
            content = " ".join(
                item.get("text", "") if isinstance(item, dict) else str(item)
                for item in content
            ).strip()
        if not content and tool_calls:
            content = _format_tool_calls(tool_calls)

        usage = data.get("usage") or {}
        return LLMResult(
            provider=provider,
            model=model,
            ok=True,
            text=content,
            latency_ms=latency_ms,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            total_tokens=usage.get("total_tokens"),
            raw={
                "finish_reason": choice.get("finish_reason"),
                "tool_calls": tool_calls,
            },
        )
    except Exception as exc:  # noqa: BLE001
        latency_ms = (time.monotonic() - start) * 1000
        return LLMResult(
            provider=provider,
            model=model,
            ok=False,
            latency_ms=latency_ms,
            error=f"{type(exc).__name__}: {exc}",
        )
