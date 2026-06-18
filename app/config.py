"""Env-driven settings: model IDs, doc path, generation defaults.

All values are overridable via environment variables (loaded from a local
``.env`` when present). Importing this module never requires a Groq key, so
``/health`` and the static UI can boot before one is configured.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel

# Project root = the directory containing the ``app`` package's parent.
ROOT_DIR = Path(__file__).resolve().parent.parent

# Load .env once, if present. Real environment variables still win.
load_dotenv(ROOT_DIR / ".env")


def _get(name: str, default: str) -> str:
    value = os.getenv(name)
    return value if value not in (None, "") else default


class Settings(BaseModel):
    """Resolved configuration. Built once via :func:`get_settings`."""

    groq_api_key: str | None = None
    groq_model: str = "llama-3.3-70b-versatile"
    groq_fast_model: str = "llama-3.1-8b-instant"
    protocol_doc: str = "data/protocol.md"
    temperature: float = 0.3
    max_tokens: int = 900
    memory_window: int = 12

    @property
    def protocol_path(self) -> Path:
        """Absolute path to the reference document."""
        doc = Path(self.protocol_doc)
        return doc if doc.is_absolute() else ROOT_DIR / doc


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Build settings from the environment (cached for the process)."""
    return Settings(
        groq_api_key=os.getenv("GROQ_API_KEY") or None,
        groq_model=_get("GROQ_MODEL", "llama-3.3-70b-versatile"),
        groq_fast_model=_get("GROQ_FAST_MODEL", "llama-3.1-8b-instant"),
        protocol_doc=_get("PROTOCOL_DOC", "data/protocol.md"),
        temperature=float(_get("TEMPERATURE", "0.3")),
        max_tokens=int(_get("MAX_TOKENS", "900")),
        memory_window=int(_get("MEMORY_WINDOW", "12")),
    )
