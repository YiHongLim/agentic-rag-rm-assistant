"""Streaming chat API.

    POST /sessions          -> {"session_id": ...}
    GET  /sessions/{id}     -> the turns so far
    POST /chat              -> server-sent events:  step -> (token | citation | sql)* -> done
    GET  /health

Every event is one line of JSON with a "type" field: `data: {"type": "token", "text": "..."}`.
The last event is always "done" ("ok" is false if something failed, preceded by an "error" event).

Run (from WSL, see README):  python -m app.api.main      (listens on 127.0.0.1:8000 only)
"""
from __future__ import annotations

import json
import logging
import os
from collections.abc import Iterator

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, field_validator

from app.api.sessions import SessionStore
from app.llm import LLMError, LLMLimitError

log = logging.getLogger("rm-assistant.api")
MAX_QUESTION_CHARS = 1000


def listen_host() -> str:
    """This machine only, unless RM_HOST says otherwise (the Docker image sets 0.0.0.0, and
    docker-compose.yml then publishes the port to 127.0.0.1 only)."""
    return os.environ.get("RM_HOST", "").strip() or "127.0.0.1"


class ChatRequest(BaseModel):
    question: str
    session_id: str | None = None

    @field_validator("question")
    @classmethod
    def _question_is_reasonable(cls, value: str) -> str:
        value = value.strip()
        if not value or len(value) > MAX_QUESTION_CHARS:
            raise ValueError(f"question must be 1 to {MAX_QUESTION_CHARS} characters")
        return value


def _sse(event: dict) -> str:
    return f"data: {json.dumps(event, default=str)}\n\n"


def _public_message(exc: Exception) -> str:
    """A short message that is safe to show: never the exception text, which may hold internals."""
    if isinstance(exc, LLMLimitError):
        return "The assistant has reached its usage limit for now. Please try again later."
    if isinstance(exc, LLMError):
        return "The language model could not be reached. Check that the gateway or Ollama is running."
    if isinstance(exc, FileNotFoundError):
        return "The client database has not been built yet (python -m app.sql.seed)."
    return "Something went wrong while answering. Please try again."


def _events(graph, store: SessionStore, session_id: str, question: str) -> Iterator[str]:
    final: dict | None = None
    try:
        for mode, chunk in graph.stream({"question": question, "steps": []}, stream_mode=["custom", "values"]):
            if mode == "custom":
                yield _sse(chunk)
            else:
                final = chunk  # the graph's full state after each step; the last one holds the response
        response = final["response"]
    except Exception as exc:  # noqa: BLE001 - the stream must always end with a done event
        log.exception("chat failed")
        yield _sse({"type": "error", "message": _public_message(exc)})
        yield _sse({"type": "done", "ok": False, "session_id": session_id, "route": None,
                    "text": "", "citations": [], "sql": None})
        return

    citations = [{"file": c.file, "page": c.page, "snippet": c.snippet} for c in response.citations]
    store.add_turn(session_id, {"question": question, "text": response.text, "route": response.route,
                                "citations": citations, "sql": response.sql})
    yield _sse({"type": "done", "ok": True, "session_id": session_id, "route": response.route,
                "text": response.text, "citations": citations, "sql": response.sql})


def create_app(graph=None, store: SessionStore | None = None) -> FastAPI:
    """graph and store can be replaced in tests; by default the real LangGraph graph is built."""
    if graph is None:
        from app.graph.build import build_graph  # imported here so tests do not need the real graph

        graph = build_graph()
    store = store or SessionStore()
    app = FastAPI(title="RM Assistant API")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.post("/sessions")
    def new_session() -> dict:
        return {"session_id": store.create()}

    @app.get("/sessions/{session_id}")
    def get_session(session_id: str) -> dict:
        session = store.get(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Unknown session")
        return session

    @app.post("/chat")
    def chat(request: ChatRequest) -> StreamingResponse:
        session_id = request.session_id
        if session_id is None:
            session_id = store.create()
        elif store.get(session_id) is None:
            raise HTTPException(status_code=404, detail="Unknown session")
        return StreamingResponse(
            _events(graph, store, session_id, request.question),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(create_app(), host=listen_host(), port=8000)
