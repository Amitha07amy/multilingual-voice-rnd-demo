"""
Smallest AI Electron adapter.

Docs:  https://docs.smallest.ai/models/documentation/llm-electron/chat-completions
Env:   SMALLEST_API_KEY
Model: electron (default)
"""

from __future__ import annotations

from typing import Optional

from ..env import get_api_key
from .base import LLMResult, post_chat_completion

URL = "https://api.smallest.ai/waves/v1/chat/completions"
DEFAULT_MODEL = "electron"
SUPPORTED_MODELS = ["electron"]


def generate(
    messages,
    model: str = DEFAULT_MODEL,
    temperature: float = 0.2,
    max_tokens: int = 512,
    api_key: Optional[str] = None,
    **kwargs,
) -> LLMResult:
    key = api_key or get_api_key("SMALLEST_API_KEY")
    if not key:
        return LLMResult(
            provider="smallest_electron",
            model=model,
            ok=False,
            error="SMALLEST_API_KEY not set (add it in the sidebar or .env)",
        )

    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        **kwargs,
    }
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }
    return post_chat_completion(
        provider="smallest_electron",
        model=model,
        url=URL,
        headers=headers,
        payload=payload,
    )
