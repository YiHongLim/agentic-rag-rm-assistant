"""The grader and the reranker must see whole passages. In the KAF factsheet "within 7 days" starts at character 700,
exactly where the grader used to stop reading, so it rejected a good search every time."""
import pytest

from app import llm
from app.ingest.index import DEFAULT_DB_DIR, get_collection
from app.rag import grader, reranker
from app.rag.baseline import Hit


@pytest.mark.parametrize("ask", [lambda h: grader.grade("q", h), lambda h: reranker.rerank("q", h)])
def test_a_fact_at_the_end_of_a_passage_is_shown_to_the_model(monkeypatch, ask):
    seen = {}
    monkeypatch.setattr(llm, "complete", lambda prompt, **k: seen.update(prompt=prompt) or "{}")
    late = Hit(text="x" * 850 + " 7 days", file="a.pdf", page=1, distance=0.1)
    ask([late, late])
    assert seen["prompt"].count("7 days") == 2


def test_no_passage_in_the_index_is_longer_than_what_they_read():
    if not DEFAULT_DB_DIR.exists():
        pytest.skip("the index has not been built")
    longest = max(len(text) for text in get_collection(DEFAULT_DB_DIR).get()["documents"])
    assert longest <= grader.CHUNK_CHARS
