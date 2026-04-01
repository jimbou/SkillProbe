# llm_client.py — LLM API Client

## Overview

Thin wrapper around an OpenAI-compatible API (closeai / deepseek-chat) with retry logic. Used by all modules that make LLM calls.

---

## Functions

### `chat_completion(messages, model=None, response_format=None) -> str`

Send a chat completion request. Returns the assistant's raw text response. Retries up to 3 times on transient errors (rate limit, timeout, connection).

### `chat_completion_json(messages, model=None) -> dict`

Like `chat_completion` but parses the response as JSON. Handles markdown code fences (strips `` ```json `` wrappers).

---

## Configuration

| Variable | Purpose | Default |
|----------|---------|---------|
| `CLOSE_API_KEY` | API key (required) | — |
| `LLM_BASE_URL` | API endpoint | `https://api.openai-proxy.org/v1` |
| `LLM_MODEL` | Model name | `deepseek-chat` |

---

## Retry Policy

- Max 3 retries
- Exponential backoff: 2s, 4s, 8s
- Retries on: `APITimeoutError`, `RateLimitError`, `APIConnectionError`
- Raises `RuntimeError` after all retries exhausted

---

## Dependencies

- `openai` Python package (installed in `.venv/`)
