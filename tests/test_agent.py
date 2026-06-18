"""Integration tests for Ren — exercised against the real Groq API.

These call Groq for real, so they need ``GROQ_API_KEY`` (from the environment
or a local ``.env``). With no key the whole suite skips cleanly rather than
failing. Because model output is non-deterministic, assertions check robust
invariants (intent, grounding, populated fields, day carried through), not
exact wording.

    python tests/test_agent.py        # prints pass/fail/skip
    pytest tests/test_agent.py        # skips without a key
"""

from __future__ import annotations

import os
import sys

# Make the project importable when run as a script.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest  # noqa: E402

from app import agent, groq_client, knowledge  # noqa: E402
from app import memory as memory_module  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.memory import SessionStore  # noqa: E402

HAS_KEY = bool(get_settings().groq_api_key)
SKIP_REASON = "GROQ_API_KEY not set — skipping real Groq integration tests"

# Skip the whole module under pytest when there is no key.
pytestmark = pytest.mark.skipif(not HAS_KEY, reason=SKIP_REASON)


def fresh_agent() -> agent.Agent:
    """Fresh session store and knowledge base, real Groq client."""
    memory_module.store = SessionStore()
    groq_client.reset_client()        # ensure the real client (no fake lingering)
    knowledge.reset_knowledge_base()
    return agent.Agent()


# --- tests ----------------------------------------------------------------

def test_onboarding_builds_profile_and_day1_checkin():
    a = fresh_agent()
    reply = a.handle("I'm Maya, 29, I want better afternoon energy", "s1")
    assert reply.intent == "onboarding"
    assert reply.profile is not None
    assert reply.profile.name and "maya" in reply.profile.name.lower()
    assert reply.profile.age == 29
    assert reply.protocol_day == 1
    session = memory_module.store.get("s1")
    assert len(session.check_ins) == 1
    assert session.check_ins[0].day == 1
    assert session.check_ins[0].questions  # at least one question extracted


def test_checkin_adapts_to_day():
    a = fresh_agent()
    a.handle("I'm Maya, 29, want better energy", "s2")  # onboard first
    day1 = a.handle("Ready for my check-in", "s2", day=1)
    day5 = a.handle("Ready for my check-in", "s2", day=5)
    assert day1.intent == "checkin" and day1.protocol_day == 1
    assert day5.intent == "checkin" and day5.protocol_day == 5
    # Day is carried deterministically; the generated questions should differ.
    assert day1.reply.strip() != day5.reply.strip()


def test_protocol_qa_is_grounded_with_sources():
    a = fresh_agent()
    reply = a.handle("Can I drink coffee at 4pm?", "s3")
    assert reply.intent == "protocol_qa"
    assert reply.grounded is True
    assert reply.sources                       # non-empty
    assert any("Caffeine" in s for s in reply.sources)


def test_out_of_scope_question_declines_gracefully():
    a = fresh_agent()
    reply = a.ask("What prescription should I take for insomnia?", "s3b")
    assert reply.grounded is True
    # Faithful refusal points elsewhere rather than inventing medical advice.
    assert any(w in reply.reply.lower() for w in ("clinician", "coach", "not part", "protocol"))


def test_memory_persists_across_calls():
    a = fresh_agent()
    a.handle("I'm Maya, 29, want better energy", "s4")
    a.handle("Ready for my check-in", "s4", day=5)
    a.handle("Can I drink coffee at 4pm?", "s4")
    session = memory_module.store.get("s4")
    assert session.protocol_day == 5           # day stuck
    assert len(session.transcript) == 6         # 3 user + 3 assistant
    assert session.profile.name and "maya" in session.profile.name.lower()


def test_retrieval_finds_caffeine_section():
    """Retrieval is pure local logic — no API call needed."""
    knowledge.reset_knowledge_base()
    kb = knowledge.get_knowledge_base()
    sections = kb.retrieve("Can I drink coffee at 4pm?", k=4)
    assert sections
    assert sections[0].title == "Caffeine Details"


# --- script runner --------------------------------------------------------

def _main() -> int:
    if not HAS_KEY:
        print(f"SKIP  all tests: {SKIP_REASON}")
        return 0
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = failed = 0
    for t in tests:
        try:
            t()
        except AssertionError as e:
            failed += 1
            print(f"FAIL  {t.__name__}: {e or 'assertion failed'}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"ERROR {t.__name__}: {type(e).__name__}: {e}")
        else:
            passed += 1
            print(f"PASS  {t.__name__}")
    print(f"\n{passed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_main())
