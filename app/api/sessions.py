"""Chat sessions kept in memory: a bounded number of sessions, each with a bounded list of turns.

Nothing is written to disk, so a restart forgets every conversation. That is deliberate for a prototype.
"""
from __future__ import annotations

import threading
import uuid
from collections import OrderedDict


class SessionStore:
    def __init__(self, max_sessions: int = 200, max_turns: int = 50) -> None:
        self._sessions: OrderedDict[str, dict] = OrderedDict()
        self._max_sessions = max_sessions
        self._max_turns = max_turns
        self._lock = threading.Lock()  # FastAPI runs sync endpoints in a thread pool

    def create(self) -> str:
        with self._lock:
            session_id = uuid.uuid4().hex
            self._sessions[session_id] = {"session_id": session_id, "turns": []}
            while len(self._sessions) > self._max_sessions:
                self._sessions.popitem(last=False)  # forget the least recently used
            return session_id

    def get(self, session_id: str) -> dict | None:
        with self._lock:
            return self._sessions.get(session_id)

    def add_turn(self, session_id: str, turn: dict) -> None:
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                return
            session["turns"] = (session["turns"] + [turn])[-self._max_turns:]
            self._sessions.move_to_end(session_id)
