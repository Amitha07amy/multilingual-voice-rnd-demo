"""
Gnani Evon 3.5 adapter.

Docs:  https://docs.gnani.ai/api/LLM/chat-completions
Env:   GNANI_API_KEY
Model: evon-v3.5 (default)
"""

from __future__ import annotations

from typing import Optional

from ..env import get_api_key
from .base import LLMResult, post_chat_completion

URL = "https://api.vachana.ai/v1/chat/completions"
DEFAULT_MODEL = "evon-v3.5"
SUPPORTED_MODELS = ["evon-v3.5"]


def generate(
    messages,
    model: str = DEFAULT_MODEL,
    temperature: float = 0.2,
    max_tokens: int = 512,
    reasoning_effort: str = "none",
    api_key: Optional[str] = None,
    **kwargs,
) -> LLMResult:
    key = api_key or get_api_key("GNANI_API_KEY")
    if not key:
        return LLMResult(
            provider="gnani",
            model=model,
            ok=False,
            error="GNANI_API_KEY not set (add it in the sidebar or .env)",
        )

    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "reasoning_effort": reasoning_effort,
        **kwargs,
    }
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }
    return post_chat_completion(
        provider="gnani",
        model=model,
        url=URL,
        headers=headers,
        payload=payload,
    )
