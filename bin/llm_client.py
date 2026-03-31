"""Thin wrapper around OpenAI-compatible API (closeai / deepseek-chat)."""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Optional

from openai import OpenAI, APITimeoutError, RateLimitError, APIConnectionError

DEFAULT_BASE_URL = "https://api.openai-proxy.org/v1"
DEFAULT_MODEL = "deepseek-chat"
MAX_RETRIES = 3
RETRY_BACKOFF = 2  # seconds, doubled each retry


def _client() -> OpenAI:
    api_key = os.environ.get("CLOSE_API_KEY")
    if not api_key:
        raise RuntimeError("CLOSE_API_KEY environment variable is not set")
    return OpenAI(
        base_url=os.environ.get("LLM_BASE_URL", DEFAULT_BASE_URL),
        api_key=api_key,
    )


def chat_completion(
    messages: List[Dict[str, str]],
    model: Optional[str] = None,
    response_format: Optional[Dict[str, str]] = None,
) -> str:
    """Send a chat completion request and return the assistant's text response.

    Retries on transient errors (rate limit, timeout, connection).
    """
    client = _client()
    model = model or os.environ.get("LLM_MODEL", DEFAULT_MODEL)

    kwargs: Dict[str, Any] = {
        "model": model,
        "messages": messages,
    }
    if response_format:
        kwargs["response_format"] = response_format

    last_err = None
    for attempt in range(MAX_RETRIES):
        try:
            resp = client.chat.completions.create(**kwargs)
            return resp.choices[0].message.content or ""
        except (APITimeoutError, RateLimitError, APIConnectionError) as e:
            last_err = e
            wait = RETRY_BACKOFF * (2 ** attempt)
            print(f"[llm_client] retry {attempt + 1}/{MAX_RETRIES} after {wait}s: {e}")
            time.sleep(wait)

    raise RuntimeError(f"LLM call failed after {MAX_RETRIES} retries: {last_err}")


def chat_completion_json(
    messages: List[Dict[str, str]],
    model: Optional[str] = None,
) -> Dict[str, Any]:
    """Like chat_completion but parses the response as JSON."""
    raw = chat_completion(messages, model=model)
    # Strip markdown code fences if present
    text = raw.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        # Remove first and last lines (``` markers)
        lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return json.loads(text)
