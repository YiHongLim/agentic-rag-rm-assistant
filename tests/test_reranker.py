"""The reranker: search wide, let the model sort the passages, keep the best ones."""
import pytest

from app import llm
from app.rag import agentic, reranker
from app.rag.baseline import TOP_K, Answer, Hit
from eval.grounding_eval import saved_sources


def hits(n):
    return [Hit(text=f"text {i}", file="a.pdf", page=i, distance=0.1) for i in range(n)]


def reply(monkeypatch, raw):
    seen = {}

    def fake(prompt, *, system=None, temperature=0.0, max_tokens=1024):
        seen["prompt"] = prompt
        return raw

    monkeypatch.setattr(llm, "complete", fake)
    return seen


def test_the_model_sees_every_passage_and_its_order_is_used(monkeypatch):
    seen = reply(monkeypatch, 'Here: {"ranking": [3, 1]}')
    assert reranker.rerank("fee?", hits(4), 2) == [2, 0]
    assert "fee?" in seen["prompt"] and all(f"text {i}" in seen["prompt"] for i in range(4))


@pytest.mark.parametrize("raw, expected", [
    ("no idea", [0, 1, 2]),                          # unreadable: keep the search's own order
    ("", [0, 1, 2]),
    ('{"ranking": [2]}', [1, 0, 2]),                 # too few: fill up in the search's order
    ('{"ranking": [2, 2, 99, 0, -1, 3]}', [1, 2, 0]),  # repeats and made-up numbers are ignored
])
def test_a_bad_reply_never_loses_or_invents_passages(monkeypatch, raw, expected):
    reply(monkeypatch, raw)
    assert reranker.rerank("q", hits(5), 3) == expected


def test_nothing_to_sort_means_no_model_call(monkeypatch):
    monkeypatch.setattr(llm, "complete", lambda *a, **k: pytest.fail("called the model"))
    assert reranker.rerank("q", [], 3) == [] and reranker.rerank("q", hits(1), 3) == [0]


def run_loop(monkeypatch, **kwargs):
    asked = []

    def search(query, n):
        asked.append(n)
        return hits(n)

    monkeypatch.setattr(agentic, "grade", lambda q, h: True)
    monkeypatch.setattr(llm, "complete", lambda *a, **k: "answer [1]")
    events = []
    monkeypatch.setattr(llm, "stream", lambda *a, **k: iter(["answer [1]"]))
    result = agentic.answer("q", retriever=search, emit=events.append, **kwargs)
    return asked, result, events


def test_the_loop_searches_wide_then_keeps_the_best(monkeypatch):
    asked, result, events = run_loop(monkeypatch, reranker=lambda q, h, keep: [7, 2])
    assert asked == [reranker.POOL] and [h.page for h in result.hits] == [7, 2]
    assert [s["step"] for s in result.trace] == ["retrieve", "rerank", "grade", "answer"]
    assert {"type": "step", "step": "rerank", "order": [7, 2], "candidates": reranker.POOL} in events


def test_without_a_reranker_the_loop_works_as_before(monkeypatch):
    asked, result, _ = run_loop(monkeypatch)
    assert asked == [TOP_K] and "rerank" not in [s["step"] for s in result.trace]


def test_the_app_reranks_by_default(monkeypatch):
    monkeypatch.setattr(agentic, "hybrid_retrieve", lambda q, n, d: hits(n))
    monkeypatch.setattr(agentic, "rerank", lambda q, h, keep: [5])
    monkeypatch.setattr(agentic, "grade", lambda q, h: True)
    monkeypatch.setattr(llm, "complete", lambda *a, **k: "answer")
    assert [h.page for h in agentic.answer("q").hits] == [5]


def test_the_grounding_check_can_replay_a_reranked_search():
    row = {"question": "q", "trace": [{"step": "retrieve", "query": "better q"}, {"step": "rerank", "order": [4, 1], "candidates": 30}],
           "retrieved": [{"file": "a.pdf", "page": 4}, {"file": "a.pdf", "page": 1}]}
    asked = []
    found = saved_sources(row, 2, lambda q, n: asked.append((q, n)) or hits(n))
    assert asked == [("better q", 30)] and [h.page for h in found] == [4, 1]
