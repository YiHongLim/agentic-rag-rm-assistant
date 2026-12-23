import pytest

from app import llm
from app.graph.router import Route
from app.graph.synthesis import ADVICE_DECLINE, SCOPE_DECLINE, combine, synthesize
from app.rag.baseline import NOT_FOUND, Answer, Citation
from app.sql.tool import CANNOT_ANSWER, SqlResult

DOCS = Answer(text="Firms must assess risk tolerance [1].", citations=[Citation("esma.pdf", 3, "risk")])
SQL = SqlResult(question="q", sql="SELECT 1", columns=["name", "aum"], rows=[("Client Alder", 1234567.0)])


@pytest.fixture(autouse=True)
def no_llm(monkeypatch):
    """Synthesis must never call the model: it could change a number."""

    def fail(*args, **kwargs):
        raise AssertionError("synthesis called the LLM")

    monkeypatch.setattr(llm, "complete", fail)


def test_advice_is_declined_with_an_explanation():
    out = synthesize(Route("out_of_scope", "advice", advice=True), None, None)
    assert out.text == ADVICE_DECLINE
    assert out.citations == [] and out.sql is None


def test_off_topic_is_declined_differently():
    out = synthesize(Route("out_of_scope", "classified"), None, None)
    assert out.text == SCOPE_DECLINE


def test_docs_answer_keeps_citations():
    out = synthesize(Route("docs", "r"), DOCS, None)
    assert out.text == DOCS.text
    assert out.citations == DOCS.citations
    assert out.sql is None


def test_sql_answer_is_the_rendered_rows_and_shows_the_query():
    out = synthesize(Route("sql", "r"), None, SQL)
    assert out.text == SQL.as_text()
    assert out.sql == "SELECT 1"


def test_both_keeps_rows_verbatim_text_citations_and_query():
    out = synthesize(Route("both", "r"), DOCS, SQL)
    assert SQL.as_text() in out.text
    assert DOCS.text in out.text
    assert out.citations == DOCS.citations
    assert out.sql == "SELECT 1"


def test_combine_still_shows_data_when_documents_have_nothing():
    assert SQL.as_text() in combine(NOT_FOUND, SQL)


def test_combine_says_so_when_the_database_cannot_answer():
    text = combine(DOCS.text, SqlResult(question="q", error="NO_QUERY"))
    assert CANNOT_ANSWER in text
    assert DOCS.text in text
