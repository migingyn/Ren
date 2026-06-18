"""The only module that talks to Groq.

Exposes two thin wrappers over the OpenAI-compatible Groq SDK:

* :func:`chat` — a normal text completion.
* :func:`chat_json` — JSON-mode completion that returns a parsed ``dict``.

The SDK client is created lazily on first use so that importing this module
(and therefore booting ``/health`` and the static UI) never requires a key.
Tests inject a fake client via :func:`set_client`.
"""

from __future__ import annotations

import json
from typing import Any, Protocol

from .config import get_settings


class MissingApiKeyError(RuntimeError):
    """Raised when a model call is attempted without a configured key."""


class _ChatClient(Protocol):
    """Minimal surface we rely on (the real Groq SDK satisfies this)."""

    @property
    def chat(self) -> Any: ...


# Lazily-built singleton; swappable by tests via set_client / reset_client.
_client: Any | None = None


def set_client(client: Any) -> None:
    """Install a client (used by tests to inject a fake)."""
    global _client
    _client = client


def reset_client() -> None:
    """Clear the cached client so the next call rebuilds it."""
    global _client
    _client = None


def _get_client() -> Any:
    global _client
    if _client is not None:
        return _client
    settings = get_settings()
    if not settings.groq_api_key:
        raise MissingApiKeyError(
            "GROQ_API_KEY is not set. Add it to your environment or .env file."
        )
    from groq import Groq  # lazy import: keeps the SDK off the import path

    _client = Groq(api_key=settings.groq_api_key)
    return _client


def _resolve_model(model: str | None, *, fast: bool) -> str:
    settings = get_settings()
    if model:
        return model
    return settings.groq_fast_model if fast else settings.groq_model


def chat(
    messages: list[dict[str, str]],
    *,
    model: str | None = None,
    fast: bool = False,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> str:
    """Run a chat completion and return the assistant's text content."""
    settings = get_settings()
    client = _get_client()
    resp = client.chat.completions.create(
        model=_resolve_model(model, fast=fast),
        messages=messages,
        temperature=settings.temperature if temperature is None else temperature,
        max_tokens=settings.max_tokens if max_tokens is None else max_tokens,
    )
    return (resp.choices[0].message.content or "").strip()


def chat_json(
    messages: list[dict[str, str]],
    *,
    model: str | None = None,
    fast: bool = True,
    temperature: float = 0.0,
    max_tokens: int | None = None,
) -> dict[str, Any]:
    """Run a JSON-mode completion and return the parsed object.

    Defaults to the fast model and temperature 0 — JSON mode is used for
    profile parsing and intent routing, where determinism matters. Returns an
    empty dict if the model emits unparseable content (callers degrade
    gracefully rather than crash).
    """
    settings = get_settings()
    client = _get_client()
    resp = client.chat.completions.create(
        model=_resolve_model(model, fast=fast),
        messages=messages,
        temperature=temperature,
        max_tokens=settings.max_tokens if max_tokens is None else max_tokens,
        response_format={"type": "json_object"},
    )
    content = resp.choices[0].message.content or "{}"
    try:
        parsed = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}
