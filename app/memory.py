"""In-process, per-session state store.

A dict behind a lock. Persists each :class:`Session` for the life of the
process; a server restart resets everything, which is acceptable for the MVP.

The store is a module-level singleton, but callers reference it as
``memory.store`` (a module attribute) rather than importing the object
directly, so tests can swap in a fresh store.
"""

from __future__ import annotations

import secrets
import threading

from .models import Session


class SessionStore:
    """Thread-safe mapping of ``session_id`` -> :class:`Session`."""

    def __init__(self) -> None:
        self._sessions: dict[str, Session] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _new_id() -> str:
        return secrets.token_hex(4)

    def exists(self, session_id: str | None) -> bool:
        if not session_id:
            return False
        with self._lock:
            return session_id in self._sessions

    def get_or_create(self, session_id: str | None = None) -> Session:
        """Return the session for ``session_id``, creating one if needed.

        When no id is given (or it is unknown), a short id is generated.
        """
        with self._lock:
            if session_id and session_id in self._sessions:
                return self._sessions[session_id]
            sid = session_id or self._new_id()
            session = Session(session_id=sid)
            self._sessions[sid] = session
            return session

    def get(self, session_id: str) -> Session | None:
        with self._lock:
            return self._sessions.get(session_id)

    def save(self, session: Session) -> None:
        with self._lock:
            self._sessions[session.session_id] = session

    def clear(self) -> None:
        with self._lock:
            self._sessions.clear()


# Module-level singleton. Reference as ``memory.store`` so it can be swapped.
store = SessionStore()
