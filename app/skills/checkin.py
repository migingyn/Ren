"""Check-in skill: day-aware check-in questions with continuity."""

from __future__ import annotations

import re

from .. import groq_client, prompts
from ..models import CheckIn, PatientProfile, Session

_NUMBERED_RE = re.compile(r"^\s*\d+[.)]\s+(.*\S)\s*$")


def _prior_summary(session: Session) -> str:
    """A compact recap of past check-ins for continuity in the prompt."""
    lines: list[str] = []
    for ci in session.check_ins:
        asked = " | ".join(ci.questions) if ci.questions else "(no questions)"
        line = f"Day {ci.day}: asked: {asked}"
        if ci.user_response:
            line += f" -- they said: {ci.user_response}"
        lines.append(line)
    return "\n".join(lines) if lines else "(no prior check-ins yet)"


def extract_questions(text: str) -> list[str]:
    """Pull numbered questions (``1.`` / ``2)`` ...) out of generated text."""
    questions = [m.group(1).strip() for line in text.splitlines()
                 if (m := _NUMBERED_RE.match(line))]
    return questions


def generate_checkin(
    day: int,
    profile: PatientProfile | None,
    session: Session,
) -> tuple[str, list[str]]:
    """Generate the check-in message and the extracted question list."""
    profile_blob = profile.model_dump(exclude_none=True) if profile else {}
    user_content = (
        f"Current protocol day: {day}\n"
        f"Profile (JSON): {profile_blob}\n"
        f"Prior check-ins:\n{_prior_summary(session)}"
    )
    messages = [
        {"role": "system", "content": prompts.CHECKIN_SYSTEM},
        {"role": "user", "content": user_content},
    ]
    text = groq_client.chat(messages)
    return text, extract_questions(text)


def run_checkin(session: Session, day: int, incoming: str | None = None) -> str:
    """Drive a check-in turn against ``session`` and record it.

    If the most recent check-in for the current day is still awaiting a
    response, attach ``incoming`` to it before generating the next one.
    """
    last = session.last_check_in()
    if incoming and last is not None and last.day == day and last.user_response is None:
        last.user_response = incoming

    text, questions = generate_checkin(day, session.profile, session)
    session.check_ins.append(CheckIn(day=day, questions=questions))
    return text
