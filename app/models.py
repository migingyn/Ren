"""Pydantic v2 state models for Ren.

These define the agent's structured state: the parsed patient profile, the
session (profile + protocol day + check-ins + transcript), and the uniform
``AgentReply`` envelope returned by every endpoint.
"""

from __future__ import annotations

from datetime import datetime, timezone

from pydantic import BaseModel, Field


def _now() -> datetime:
    return datetime.now(timezone.utc)


class PatientProfile(BaseModel):
    """Structured profile parsed from unstructured onboarding text.

    Unknowns stay null/empty; nothing is inferred. ``raw_notes`` preserves
    anything useful that did not map cleanly onto a field.
    """

    name: str | None = None
    age: int | None = None
    primary_goals: list[str] = Field(default_factory=list)
    sleep_habits: str | None = None
    activity_level: str | None = None
    diet_notes: str | None = None
    constraints: list[str] = Field(default_factory=list)
    motivations: str | None = None
    raw_notes: str | None = None


class Turn(BaseModel):
    """A single message in the running transcript."""

    role: str  # "user" or "assistant"
    content: str
    ts: datetime = Field(default_factory=_now)


class CheckIn(BaseModel):
    """A daily check-in: the questions asked and the user's later response."""

    day: int
    questions: list[str] = Field(default_factory=list)
    user_response: str | None = None
    agent_summary: str | None = None
    ts: datetime = Field(default_factory=_now)


class Session(BaseModel):
    """Per-session state held in-process for the life of the session."""

    session_id: str
    profile: PatientProfile | None = None
    protocol_day: int = 1
    check_ins: list[CheckIn] = Field(default_factory=list)
    transcript: list[Turn] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=_now)

    def add_turn(self, role: str, content: str) -> Turn:
        """Append a turn to the transcript and return it."""
        turn = Turn(role=role, content=content)
        self.transcript.append(turn)
        return turn

    def recent_turns(self, window: int) -> list[Turn]:
        """Return the last ``window`` transcript turns (most recent last)."""
        if window <= 0:
            return []
        return self.transcript[-window:]

    def last_check_in(self) -> CheckIn | None:
        """Return the most recent check-in, or None if there are none."""
        return self.check_ins[-1] if self.check_ins else None


class AgentReply(BaseModel):
    """Uniform response envelope returned by every agent endpoint."""

    session_id: str
    intent: str
    reply: str
    protocol_day: int
    profile: PatientProfile | None = None
    grounded: bool = False
    sources: list[str] = Field(default_factory=list)
