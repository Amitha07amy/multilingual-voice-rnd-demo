"""
Sarvam 105B adapter.

Docs:  https://docs.sarvam.ai/api-reference/chat/chat-completions-v1
Env:   SARVAM_API_KEY
Model: sarvam-105b-conversations (default) or sarvam-105b
"""

from __future__ import annotations

from typing import Optional

from ..env import get_api_key
from .base import LLMResult, post_chat_completion

URL = "https://api.sarvam.ai/v1/chat/completions"
DEFAULT_MODEL = "sarvam-105b-conversations"
SUPPORTED_MODELS = ["sarvam-105b-conversations", "sarvam-105b"]


def generate(
    messages,
    model: str = DEFAULT_MODEL,
    temperature: float = 0.2,
    max_tokens: int = 512,
    api_key: Optional[str] = None,
    **kwargs,
) -> LLMResult:
    key = api_key or get_api_key("SARVAM_API_KEY")
    if not key:
        return LLMResult(
            provider="sarvam",
            model=model,
            ok=False,
            error="SARVAM_API_KEY not set (add it in the sidebar or .env)",
        )

    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        **kwargs,
    }
    headers = {
        "api-subscription-key": key,
        "Content-Type": "application/json",
    }
    return post_chat_completion(
        provider="sarvam",
        model=model,
        url=URL,
        headers=headers,
        payload=payload,
    )
