"""
Gemini - TEXT track only.

Docs:  https://ai.google.dev/gemini-api/docs/openai
Env:   GEMINI_API_KEY
Model: gemini-2.5-flash (default)
"""

from __future__ import annotations

from typing import Optional

from ..env import get_api_key
from .base import LLMResult, post_chat_completion

URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
DEFAULT_MODEL = "gemini-3.5-flash-lite"
SUPPORTED_MODELS = ["gemini-3.5-flash-lite", "gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash"]


def generate(
    messages,
    model: str = DEFAULT_MODEL,
    temperature: float = 0.2,
    max_tokens: int = 512,
    api_key: Optional[str] = None,
    **kwargs,
) -> LLMResult:
    key = api_key or get_api_key("GEMINI_API_KEY")
    if not key:
        return LLMResult(
            provider="gemini_text",
            model=model,
            ok=False,
            error="GEMINI_API_KEY not set (add it in the sidebar or .env)",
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
        provider="gemini_text",
        model=model,
        url=URL,
        headers=headers,
        payload=payload,
    )
