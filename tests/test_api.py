"""The API is tested with a fake graph, so these tests cover only sessions, validation and the event stream."""
import json

import pytest
from fastapi.testclient import TestClient

from app.api.main import create_app
from app.api.sessions import SessionStore
from app.graph.synthesis import Response
from app.rag.baseline import Citation


class FakeGraph:
    """Mimics compiled_graph.stream(..., stream_mode=["custom", "values"])."""

    def __init__(self, events=None, error: Exception | None = None):
        self.events = events if events is not None else [
            {"type": "step", "step": "route", "route": "docs"},
            {"type": "token", "text": "Hello "},
            {"type": "token", "text": "there"},
            {"type": "citation", "file": "a.pdf", "page": 3, "snippet": "s"},
        ]
        self.error = error
        self.inputs = []

    def stream(self, state, stream_mode):
        assert list(stream_mode) == ["custom", "values"]
        self.inputs.append(state)
        for event in self.events:
            yield "custom", event
        if self.error:
            raise self.error
        response = Response("Hello there", "docs", [Citation("a.pdf", 3, "s")], sql=None)
        yield "values", {"question": state["question"], "response": response}


def parse(body: str) -> list[dict]:
    return [json.loads(block[len("data: "):]) for block in body.strip().split("\n\n") if block.strip()]


@pytest.fixture
def client():
    return TestClient(create_app(graph=FakeGraph(), store=SessionStore()))


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_chat_streams_events_in_contract_order_and_ends_with_done(client):
    resp = client.post("/chat", json={"question": "What is the fee?"})
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    events = parse(resp.text)
    kinds = [e["type"] for e in events]
    assert kinds[0] == "step" and kinds[-1] == "done" and kinds.count("done") == 1
    assert set(kinds[:-1]) <= {"step", "token", "citation", "sql"}
    done = events[-1]
    assert done["ok"] is True and done["text"] == "Hello there" and done["route"] == "docs"
    assert done["citations"] == [{"file": "a.pdf", "page": 3, "snippet": "s"}]
    assert done["session_id"]


def test_chat_keeps_the_conversation_in_a_session(client):
    sid = client.post("/sessions").json()["session_id"]
    client.post("/chat", json={"question": "first?", "session_id": sid})
    client.post("/chat", json={"question": "second?", "session_id": sid})
    turns = client.get(f"/sessions/{sid}").json()["turns"]
    assert [t["question"] for t in turns] == ["first?", "second?"]
    assert turns[0]["text"] == "Hello there" and turns[0]["route"] == "docs"


def test_chat_without_a_session_creates_one(client):
    done = parse(client.post("/chat", json={"question": "hi?"}).text)[-1]
    assert client.get(f"/sessions/{done['session_id']}").status_code == 200


def test_unknown_session_is_404(client):
    assert client.post("/chat", json={"question": "hi?", "session_id": "nope"}).status_code == 404
    assert client.get("/sessions/nope").status_code == 404


@pytest.mark.parametrize("body", [{}, {"question": ""}, {"question": "   "}, {"question": "x" * 1001}])
def test_bad_questions_are_rejected(client, body):
    assert client.post("/chat", json=body).status_code == 422


def test_a_failure_becomes_an_error_event_then_done_without_leaking_details():
    secret = "boom sk-should-never-appear"
    app = create_app(graph=FakeGraph(error=RuntimeError(secret)), store=SessionStore())
    resp = TestClient(app).post("/chat", json={"question": "hi?"})
    events = parse(resp.text)
    assert [e["type"] for e in events][-2:] == ["error", "done"]
    assert events[-1]["ok"] is False
    assert secret not in resp.text


def test_session_store_evicts_the_oldest_session_and_caps_turns():
    store = SessionStore(max_sessions=2, max_turns=2)
    a, b, c = store.create(), store.create(), store.create()
    assert store.get(a) is None and store.get(b) is not None and store.get(c) is not None
    for i in range(5):
        store.add_turn(c, {"question": f"q{i}"})
    assert [t["question"] for t in store.get(c)["turns"]] == ["q3", "q4"]


def test_listen_host_is_local_only_unless_told_otherwise(monkeypatch):
    from app.api.main import listen_host

    monkeypatch.delenv("RM_HOST", raising=False)
    assert listen_host() == "127.0.0.1"
    monkeypatch.setenv("RM_HOST", "0.0.0.0")
    assert listen_host() == "0.0.0.0"
    monkeypatch.setenv("RM_HOST", "  ")
    assert listen_host() == "127.0.0.1"
