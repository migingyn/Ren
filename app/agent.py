"""Agent orchestrator: intent routing, skill dispatch, and memory updates.

This is the hand-built router the PRD calls for — a deterministic guard for the
first turn, an LLM fallback router, then dispatch to one of the skills. Memory
is referenced as ``memory.store`` (a module attribute) so tests can swap it.
"""

from __future__ import annotations

import re

from . import groq_client, memory, prompts
from .models import AgentReply, Session
from .skills import checkin, onboarding, protocol_qa

ALLOWED_INTENTS = {"onboarding", "checkin", "protocol_qa", "smalltalk"}

# Hints that a first message is a self-description (for the deterministic guard).
_ONBOARDING_HINTS = re.compile(
    r"\b(i'?m|i am|my name|years? old|goal|goals|sleep)\b", re.IGNORECASE
)


def _looks_like_self_description(message: str) -> bool:
    word_count = len(message.split())
    return word_count > 6 or bool(_ONBOARDING_HINTS.search(message))


def route(message: str, session: Session) -> str:
    """Pick an intent for ``message`` within ``session``.

    Deterministic guard first (no profile + looks like a self-description ->
    onboarding), then an LLM router on the fast model. Unknown results fall
    back to smalltalk.
    """
    if session.profile is None and _looks_like_self_description(message):
        return "onboarding"

    try:
        data = groq_client.chat_json(
            [
                {"role": "system", "content": prompts.ROUTER_SYSTEM},
                {"role": "user", "content": message},
            ]
        )
    except Exception:
        return "smalltalk"

    intent = data.get("intent")
    return intent if intent in ALLOWED_INTENTS else "smalltalk"


class Agent:
    """Stateless orchestrator; all state lives in the session store."""

    def handle(
        self,
        query: str,
        session_id: str | None = None,
        day: int | None = None,
    ) -> AgentReply:
        session = memory.store.get_or_create(session_id)
        if day is not None:
            session.protocol_day = day

        session.add_turn("user", query)
        intent = route(query, session)

        if intent == "onboarding":
            reply = self._do_onboarding(session, query, day)
        elif intent == "checkin":
            reply = self._do_checkin(session, query)
        elif intent == "protocol_qa":
            reply = self._do_protocol_qa(session, query)
        else:
            intent = "smalltalk"
            reply = self._do_smalltalk(session, query)

        return self._finalize(session, reply)

    def onboard(self, text: str, session_id: str | None = None) -> AgentReply:
        """Force onboarding, bypassing the router (for the /onboard endpoint)."""
        session = memory.store.get_or_create(session_id)
        session.add_turn("user", text)
        reply = self._do_onboarding(session, text, day=None)
        return self._finalize(session, reply)

    def ask(self, question: str, session_id: str | None = None) -> AgentReply:
        """Force grounded protocol Q&A (for the /ask endpoint)."""
        session = memory.store.get_or_create(session_id)
        session.add_turn("user", question)
        reply = self._do_protocol_qa(session, question)
        return self._finalize(session, reply)

    def _finalize(self, session: Session, reply: AgentReply) -> AgentReply:
        session.add_turn("assistant", reply.reply)
        memory.store.save(session)
        return reply

    # --- intent handlers --------------------------------------------------

    def _do_onboarding(self, session: Session, query: str, day: int | None) -> AgentReply:
        profile = onboarding.parse_profile(query)
        session.profile = profile
        # Onboarding starts the protocol at Day 1 unless a day was forced.
        if day is None:
            session.protocol_day = 1

        welcome_msg = onboarding.welcome(profile)
        checkin_msg = checkin.run_checkin(session, session.protocol_day)
        reply = f"{welcome_msg}\n\n{checkin_msg}"
        return AgentReply(
            session_id=session.session_id,
            intent="onboarding",
            reply=reply,
            protocol_day=session.protocol_day,
            profile=profile,
        )

    def _do_checkin(self, session: Session, query: str) -> AgentReply:
        text = checkin.run_checkin(session, session.protocol_day, incoming=query)
        return AgentReply(
            session_id=session.session_id,
            intent="checkin",
            reply=text,
            protocol_day=session.protocol_day,
            profile=session.profile,
        )

    def _do_protocol_qa(self, session: Session, query: str) -> AgentReply:
        text, sources = protocol_qa.answer(query)
        return AgentReply(
            session_id=session.session_id,
            intent="protocol_qa",
            reply=text,
            protocol_day=session.protocol_day,
            profile=session.profile,
            grounded=True,
            sources=sources,
        )

    def _do_smalltalk(self, session: Session, query: str) -> AgentReply:
        recent = session.recent_turns(get_window())
        messages = [{"role": "system", "content": prompts.SMALLTALK_SYSTEM}]
        messages += [{"role": t.role, "content": t.content} for t in recent]
        text = groq_client.chat(messages)
        return AgentReply(
            session_id=session.session_id,
            intent="smalltalk",
            reply=text,
            protocol_day=session.protocol_day,
            profile=session.profile,
        )


def get_window() -> int:
    from .config import get_settings

    return get_settings().memory_window


_agent: Agent | None = None


def get_agent() -> Agent:
    """Lazily build the orchestrator (cached factory)."""
    global _agent
    if _agent is None:
        _agent = Agent()
    return _agent
