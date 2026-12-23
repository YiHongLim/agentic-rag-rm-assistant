import pytest

from app import llm
from app.rag import agentic
from app.rag.agentic import MAX_RETRIES, answer
from app.rag.baseline import NOT_FOUND, Hit
from app.rag.grader import grade, parse_grade, rewrite_query


def hit(text="some text", file="a.pdf", page=1):
    return Hit(text=text, file=file, page=page, distance=0.1)


# ---------- grader parsing ----------

def test_parse_grade_reads_json_even_with_extra_text():
    assert parse_grade('{"sufficient": true}') is True
    assert parse_grade('Sure! ```json\n{"sufficient": false, "reason": "x"}\n```') is False


def test_parse_grade_accepts_yes_no_words_and_fails_open_on_garbage():
    assert parse_grade("YES") is True
    assert parse_grade("No, the sources do not cover it.") is False
    assert parse_grade("¯\\_(ツ)_/¯") is True  # unreadable grader output must not block answering


def test_grade_makes_one_llm_call_with_numbered_sources(monkeypatch):
    seen = {}

    def fake(prompt, *, system=None, temperature=0.0, max_tokens=1024):
        seen["prompt"] = prompt
        return '{"sufficient": false}'

    monkeypatch.setattr(llm, "complete", fake)
    assert grade("fee?", [hit("text one"), hit("text two")]) is False
    assert "[1]" in seen["prompt"] and "text two" in seen["prompt"] and "fee?" in seen["prompt"]


def test_rewrite_query_returns_a_single_clean_line(monkeypatch):
    monkeypatch.setattr(llm, "complete", lambda *a, **k: '"management fee KAF Bond Fund KBF"\nextra explanation')
    assert rewrite_query("fee?", [hit()]) == "management fee KAF Bond Fund KBF"


def test_rewrite_query_falls_back_to_original_when_empty(monkeypatch):
    monkeypatch.setattr(llm, "complete", lambda *a, **k: "   ")
    assert rewrite_query("fee?", [hit()]) == "fee?"


def test_rewrite_prompt_lists_the_queries_already_tried(monkeypatch):
    seen = {}

    def fake(prompt, *, system=None, temperature=0.0, max_tokens=1024):
        seen["prompt"] = prompt
        return "another query"

    monkeypatch.setattr(llm, "complete", fake)
    rewrite_query("fee?", [hit()], tried=["fee?", "KAF fee"])
    assert "KAF fee" in seen["prompt"] and "fee?" in seen["prompt"]
    assert "do not repeat" in seen["prompt"].lower()


def test_rewrite_query_strips_quotes_and_boolean_operators(monkeypatch):
    monkeypatch.setattr(
        llm, "complete", lambda *a, **k: 'KAF Bond Fund fee" OR "KAF Bond Fund expense ratio" AND fees'
    )
    assert rewrite_query("fee?", [hit()]) == "KAF Bond Fund fee KAF Bond Fund expense ratio fees"


# ---------- agentic loop ----------

class Script:
    """Fake LLM that answers by the kind of prompt it receives, and records the calls."""

    def __init__(self, grades, rewrites=("better query",), final="The fee is 0.4% [1]."):
        self.grades = list(grades)
        self.rewrites = list(rewrites)
        self.final = final
        self.calls = []

    def __call__(self, prompt, *, system=None, temperature=0.0, max_tokens=1024):
        kind = "grade" if "sufficient" in (system or "") else "rewrite" if "rewrite" in (system or "").lower() else "answer"
        self.calls.append(kind)
        if kind == "grade":
            return '{"sufficient": %s}' % str(self.grades.pop(0)).lower()
        if kind == "rewrite":
            return self.rewrites.pop(0)
        return self.final


def test_sufficient_first_time_means_no_rewrite(monkeypatch):
    script = Script(grades=[True])
    monkeypatch.setattr(llm, "complete", script)
    result = answer("fee?", retriever=lambda q, k: [hit()])
    assert script.calls == ["grade", "answer"]
    assert result.text == "The fee is 0.4% [1]."
    assert result.citations[0].page == 1
    assert [s["step"] for s in result.trace] == ["retrieve", "grade", "answer"]


def test_insufficient_then_sufficient_rewrites_once_and_uses_new_hits(monkeypatch):
    script = Script(grades=[False, True])
    monkeypatch.setattr(llm, "complete", script)
    queries = []

    def retriever(q, k):
        queries.append(q)
        return [hit(page=1)] if len(queries) == 1 else [hit(page=7)]

    result = answer("fee?", retriever=retriever)
    assert queries == ["fee?", "better query"]
    assert script.calls == ["grade", "rewrite", "grade", "answer"]
    assert result.hits[0].page == 7


def test_retry_loop_is_capped(monkeypatch):
    script = Script(grades=[False] * 10, rewrites=["q2", "q3", "q4", "q5"])
    monkeypatch.setattr(llm, "complete", script)
    queries = []

    def retriever(q, k):
        queries.append(q)
        return [hit()]

    answer("fee?", retriever=retriever)
    assert MAX_RETRIES == 2
    assert len(queries) == 1 + MAX_RETRIES
    assert script.calls.count("rewrite") == MAX_RETRIES
    assert script.calls[-1] == "answer"


def test_loop_stops_when_the_rewrite_repeats_the_original_question(monkeypatch):
    script = Script(grades=[False, False], rewrites=["Fee?"])  # same as the question, ignoring case
    monkeypatch.setattr(llm, "complete", script)
    queries = []

    def retriever(q, k):
        queries.append(q)
        return [hit()]

    result = answer("fee?", retriever=retriever)
    assert queries == ["fee?"]  # no pointless second search
    assert script.calls == ["grade", "rewrite", "answer"]
    assert [s["step"] for s in result.trace][-2:] == ["rewrite_repeated", "answer"]


def test_loop_stops_when_a_later_rewrite_repeats_an_earlier_one(monkeypatch):
    script = Script(grades=[False, False, False], rewrites=["q2", "q2"])
    monkeypatch.setattr(llm, "complete", script)
    queries = []

    def retriever(q, k):
        queries.append(q)
        return [hit()]

    answer("fee?", retriever=retriever)
    assert queries == ["fee?", "q2"]
    assert script.calls == ["grade", "rewrite", "grade", "rewrite", "answer"]


def test_never_sufficient_returns_not_found_when_configured(monkeypatch):
    script = Script(grades=[False] * 3, rewrites=["q2", "q3"])
    monkeypatch.setattr(llm, "complete", script)
    result = answer("fee?", retriever=lambda q, k: [hit()], refuse_if_insufficient=True)
    assert result.text == NOT_FOUND
    assert "answer" not in script.calls


def test_no_hits_at_all_is_not_found_without_answer_call(monkeypatch):
    script = Script(grades=[])
    monkeypatch.setattr(llm, "complete", script)
    result = answer("fee?", retriever=lambda q, k: [])
    assert result.text == NOT_FOUND
    assert script.calls == []


# ---------- streaming events (used by the API) ----------

def test_emit_reports_each_step_then_streams_the_answer_tokens(monkeypatch):
    script = Script(grades=[False, True])
    monkeypatch.setattr(llm, "complete", script)
    monkeypatch.setattr(llm, "stream", lambda prompt, *, system=None, temperature=0.0, max_tokens=1024: iter(["The fee ", "is 0.4% [1]."]))
    events = []
    result = answer("fee?", retriever=lambda q, k: [hit()], emit=events.append)

    kinds = [e["type"] for e in events]
    assert kinds == ["step"] * (kinds.count("step")) + ["token"] * 2  # all steps first, then the tokens
    assert [e["step"] for e in events if e["type"] == "step"] == ["retrieve", "grade", "rewrite", "retrieve", "grade", "answer"]
    assert "answer" not in script.calls  # the answer came from the stream, not a second call
    assert result.text == "The fee is 0.4% [1]."
    assert result.citations[0].page == 1


def test_emit_is_optional_and_the_answer_is_the_same(monkeypatch):
    monkeypatch.setattr(llm, "complete", Script(grades=[True]))
    assert answer("fee?", retriever=lambda q, k: [hit()]).text == "The fee is 0.4% [1]."


def test_emit_reports_steps_even_when_nothing_is_found(monkeypatch):
    monkeypatch.setattr(llm, "complete", Script(grades=[]))
    events = []
    result = answer("fee?", retriever=lambda q, k: [], emit=events.append)
    assert result.text == NOT_FOUND
    assert [e["type"] for e in events] == ["step"]


def test_agentic_module_does_not_import_a_provider_sdk():
    source = open(agentic.__file__, encoding="utf-8").read()
    for sdk in ("anthropic", "google.generativeai", "openai"):
        assert f"import {sdk}" not in source


def test_max_retries_constant_matches_claude_md_rule():
    assert MAX_RETRIES <= 2
    assert pytest is not None
