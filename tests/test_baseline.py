import pytest
from pdfutil import FEES, RISK, make_pdf

from app import llm
from app.ingest.index import index_pdfs
from app.rag.baseline import NOT_FOUND, Hit, answer, build_prompt, extract_citations, retrieve


def three_hits():
    return [
        Hit("Equity limit text A", "a.pdf", 3, 0.20),
        Hit("Fee text B", "b.pdf", 7, 0.30),
        Hit("KYC text C", "c.pdf", 1, 0.40),
    ]


# ---------- prompt ----------

def test_build_prompt_numbers_sources_and_includes_question():
    system, user = build_prompt("What is the limit?", three_hits())
    assert "[1] a (a.pdf, page 3)" in user
    assert "[3] c (c.pdf, page 1)" in user
    assert "Equity limit text A" in user
    assert "What is the limit?" in user
    assert "only" in system.lower()  # answer from the sources only
    assert "advice" in system.lower()  # no personalised investment advice (CLAUDE.md hard rule)


# ---------- citation parsing ----------

def test_extract_citations_maps_numbers_dedups_and_keeps_first_use_order():
    text = "The limit is X [2]. Also Y [1][2]. Combined [1, 3]."
    cites = extract_citations(text, three_hits())
    assert [(c.file, c.page) for c in cites] == [("b.pdf", 7), ("a.pdf", 3), ("c.pdf", 1)]


def test_extract_citations_tolerates_extra_words_inside_brackets():
    # Seen with llama3.1:8b: "[1, page 23]". The page number 23 must NOT be read as source 23.
    cites = extract_citations("Costs matter [1, page 23] and also [2, 3, p. 5].", three_hits())
    assert [(c.file, c.page) for c in cites] == [("a.pdf", 3), ("b.pdf", 7), ("c.pdf", 1)]


def test_extract_citations_ignores_numbers_that_are_not_sources():
    assert extract_citations("see [9] and [0] and [text]", three_hits()) == []


def test_citation_snippet_is_short_and_whitespace_normalised():
    long_hit = Hit("word  \n " * 200, "a.pdf", 1, 0.1)
    snippet = extract_citations("[1]", [long_hit])[0].snippet
    assert len(snippet) <= 201 and snippet.endswith("…")
    assert "\n" not in snippet and "  " not in snippet
    assert extract_citations("[1]", three_hits())[0].snippet == "Equity limit text A"


# ---------- answer ----------

def test_answer_calls_llm_once_and_returns_text_with_citations(monkeypatch):
    seen = {"calls": 0}

    def fake_complete(prompt, *, system=None, temperature=0.0, max_tokens=1024):
        seen.update(prompt=prompt, system=system, temperature=temperature)
        seen["calls"] += 1
        return "  Equity is capped at 60% [1].\n"

    monkeypatch.setattr(llm, "complete", fake_complete)
    asked = {}

    def retriever(question, k):
        asked.update(question=question, k=k)
        return three_hits()[:k]

    res = answer("What is the cap?", k=3, retriever=retriever)
    assert asked == {"question": "What is the cap?", "k": 3}
    assert seen["calls"] == 1
    assert seen["temperature"] == 0
    assert "What is the cap?" in seen["prompt"]
    assert res.text == "Equity is capped at 60% [1]."
    assert [(c.file, c.page) for c in res.citations] == [("a.pdf", 3)]
    assert len(res.hits) == 3


def test_answer_without_hits_does_not_call_llm(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("LLM must not be called when nothing was retrieved")

    monkeypatch.setattr(llm, "complete", boom)
    res = answer("Anything?", retriever=lambda q, k: [])
    assert res.text == NOT_FOUND
    assert res.citations == []
    assert res.hits == []


def test_answer_with_uncited_reply_has_no_citations(monkeypatch):
    monkeypatch.setattr(llm, "complete", lambda *a, **k: "I do not know.")
    res = answer("Q?", retriever=lambda q, k: three_hits())
    assert res.text == "I do not know."
    assert res.citations == []
    assert len(res.hits) == 3  # hits are still returned for the eval step


# ---------- retrieval against a real (tiny) index ----------

def test_retrieve_returns_ranked_hits_with_file_page_and_distance(tmp_path):
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    make_pdf(pdf_dir / "policy.pdf", [FEES, RISK])
    index_pdfs(pdf_dir, tmp_path / "db")

    hits = retrieve("maximum equity exposure for a cautious investor", k=2, persist_dir=tmp_path / "db")
    assert (hits[0].file, hits[0].page) == ("policy.pdf", 2)
    assert "Equity" in hits[0].text
    assert hits[0].distance <= hits[1].distance


def test_retrieve_rejects_bad_k(tmp_path):
    with pytest.raises(ValueError):
        retrieve("q", k=0, persist_dir=tmp_path / "db")
