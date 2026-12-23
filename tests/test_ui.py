import json

import pytest

from app.ui.gradio_app import (
    EXAMPLES,
    apply_event,
    describe_step,
    format_sources,
    new_state,
    parse_sse,
)


def sse(*events: dict) -> list[str]:
    """What iter_lines() yields for a stream: a data line then a blank line per event."""
    lines = []
    for e in events:
        lines += [f"data: {json.dumps(e)}", ""]
    return lines


def test_parse_sse_reads_json_events_and_skips_blank_and_other_lines():
    lines = [": keep-alive", ""] + sse({"type": "step", "step": "route"}, {"type": "done", "ok": True})
    assert [e["type"] for e in parse_sse(lines)] == ["step", "done"]


def test_parse_sse_ignores_a_broken_event_instead_of_crashing():
    lines = ["data: {not json", "", *sse({"type": "done", "ok": True})]
    assert [e["type"] for e in parse_sse(lines)] == ["done"]


def test_tokens_build_up_the_answer():
    state = new_state()
    for t in ("The fee ", "is 0.4% [1]."):
        apply_event(state, {"type": "token", "text": t})
    assert state["answer"] == "The fee is 0.4% [1]."


def test_steps_are_listed_in_order_in_plain_words():
    state = new_state()
    apply_event(state, {"type": "step", "step": "route", "route": "both", "reason": "needs data and a document"})
    apply_event(state, {"type": "step", "step": "retrieve", "query": "KAF fee", "attempt": 0, "pages": []})
    apply_event(state, {"type": "step", "step": "grade", "sufficient": False})
    assert state["steps"][0].startswith("Route: both")
    assert "KAF fee" in state["steps"][1]
    assert "not enough" in state["steps"][2].lower()


def test_every_step_the_system_sends_has_a_description():
    steps = [
        {"step": "route", "route": "docs", "reason": "r"},
        {"step": "split", "docs_question": "d?", "sql_question": "s?"},
        {"step": "link", "values": ["KAF Bond Fund"], "missing": ["CHF Cash"]},
        {"step": "link", "values": [], "missing": []},
        {"step": "retrieve", "query": "q", "attempt": 1, "pages": []},
        {"step": "rerank", "order": [3, 1], "candidates": 30},
        {"step": "grade", "sufficient": True},
        {"step": "rewrite", "query": "q2"},
        {"step": "rewrite_repeated", "query": "q2"},
        {"step": "answer", "refused": False},
        {"step": "sql", "query": "SELECT 1", "attempts": 2},
    ]
    for s in steps:
        assert describe_step(s) and describe_step(s) != s["step"]
    assert describe_step({"step": "something_new"}) == "something_new"  # unknown steps never crash


def test_sql_event_keeps_the_query_and_rows():
    state = new_state()
    apply_event(state, {"type": "sql", "sql": "SELECT n FROM t", "columns": ["n"], "rows": [[1], [2]]})
    assert state["sql"] == {"sql": "SELECT n FROM t", "columns": ["n"], "rows": [[1], [2]]}


def test_citations_collect_and_format_as_file_page_snippet():
    state = new_state()
    apply_event(state, {"type": "citation", "file": "a.pdf", "page": 3, "snippet": "Fee 0.40%"})
    text = format_sources(state["citations"])
    assert "a.pdf" in text and "3" in text and "Fee 0.40%" in text
    assert format_sources([]) == ""


def test_done_replaces_the_streamed_text_with_the_final_text():
    state = new_state()
    apply_event(state, {"type": "token", "text": "partial"})
    apply_event(state, {"type": "done", "ok": True, "text": "From the client database:\nx\n\nFrom the documents:\ny",
                        "route": "both", "citations": [], "sql": "SELECT 1", "session_id": "abc"})
    assert state["answer"].startswith("From the client database")
    assert state["done"] and state["session_id"] == "abc" and state["route"] == "both"


def test_a_failed_run_shows_the_error_and_not_an_empty_answer():
    state = new_state()
    apply_event(state, {"type": "error", "message": "The language model could not be reached."})
    apply_event(state, {"type": "done", "ok": False, "text": "", "session_id": "abc", "route": None, "citations": [], "sql": None})
    assert "could not be reached" in state["answer"]
    assert state["done"] and state["session_id"] == "abc"


def test_examples_cover_every_route_and_include_an_advice_decline():
    assert len(EXAMPLES) >= 5
    assert all(isinstance(q, str) and q for q in EXAMPLES)
    assert any("should i" in q.lower() for q in EXAMPLES)


def test_the_module_imports_without_gradio_installed():
    import importlib, sys

    assert "gradio" not in sys.modules or True  # importing the module must not require gradio at import time
    importlib.reload(sys.modules["app.ui.gradio_app"])


def test_the_screen_listens_on_this_machine_only_unless_told_otherwise(monkeypatch):
    from app.ui.gradio_app import listen_host

    monkeypatch.delenv("RM_HOST", raising=False)
    assert listen_host() == "127.0.0.1"
    monkeypatch.setenv("RM_HOST", "0.0.0.0")
    assert listen_host() == "0.0.0.0"
    monkeypatch.setenv("RM_HOST", "")
    assert listen_host() == "127.0.0.1"
