"""Onboarding skill: unstructured text -> structured profile + warm welcome."""

from __future__ import annotations

from .. import groq_client, prompts
from ..models import PatientProfile


def parse_profile(text: str) -> PatientProfile:
    """Extract a :class:`PatientProfile` from free-text self-description.

    Tolerant by design: missing or extra keys are fine, and on any failure we
    return a profile that at least preserves the original text in ``raw_notes``
    rather than hard-failing.
    """
    messages = [
        {"role": "system", "content": prompts.PROFILE_PARSE_SYSTEM},
        {"role": "user", "content": text},
    ]
    try:
        data = groq_client.chat_json(messages)
    except Exception:
        data = {}

    if not data:
        return PatientProfile(raw_notes=text)

    try:
        # Pydantic ignores unknown keys by default and validates the rest.
        profile = PatientProfile.model_validate(_coerce(data))
    except Exception:
        return PatientProfile(raw_notes=text)

    # Always keep the original text available if the model captured nothing.
    if profile.raw_notes is None and _is_empty(profile):
        profile.raw_notes = text
    return profile


def welcome(profile: PatientProfile) -> str:
    """Generate a short, warm welcome reflecting the person's main goal."""
    known = profile.model_dump(exclude_none=True)
    messages = [
        {"role": "system", "content": prompts.WELCOME_SYSTEM},
        {
            "role": "user",
            "content": f"Here is what I know about them (JSON):\n{known}",
        },
    ]
    return groq_client.chat(messages)


def _coerce(data: dict) -> dict:
    """Normalize a few loose shapes the model might emit."""
    out = dict(data)
    # Lists sometimes come back as a single string.
    for key in ("primary_goals", "constraints"):
        val = out.get(key)
        if isinstance(val, str):
            out[key] = [val] if val.strip() else []
    # Age might arrive as a numeric string.
    age = out.get("age")
    if isinstance(age, str):
        digits = "".join(ch for ch in age if ch.isdigit())
        out["age"] = int(digits) if digits else None
    return out


def _is_empty(profile: PatientProfile) -> bool:
    return profile.model_dump(exclude_none=True, exclude_defaults=True) == {}
