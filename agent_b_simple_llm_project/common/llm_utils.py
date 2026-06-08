"""Minimal OpenAI-compatible chat client for Ollama Cloud or local Ollama gateway."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any


def call_llm(system_prompt: str, user_prompt: str, temperature: float = 0.0) -> str:
    """Call an OpenAI-compatible /v1/chat/completions endpoint.

    Works with Ollama Cloud/OpenAI-compatible gateways when these are configured:
    - OLLAMA_BASE_URL=https://.../v1
    - OLLAMA_API_KEY=...
    - OLLAMA_MODEL=gpt-oss:120b or your provider's exact model id
    """
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1").rstrip("/")
    model = os.getenv("OLLAMA_MODEL", "gpt-oss:120b")
    api_key = os.getenv("OLLAMA_API_KEY", "")
    timeout = float(os.getenv("OLLAMA_TIMEOUT_SECONDS", "120"))

    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
    }

    request = urllib.request.Request(
        url=f"{base_url}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            **({"Authorization": f"Bearer {api_key}"} if api_key else {}),
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"LLM HTTP error {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Could not connect to LLM endpoint: {exc}") from exc

    try:
        return body["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"Unexpected LLM response shape: {body}") from exc


def extract_json_object(text: str) -> dict[str, Any]:
    """Extract first JSON object from LLM text."""
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"No JSON object found in: {text!r}")
    return json.loads(text[start : end + 1])
