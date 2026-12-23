"""Multi-hop questions: the database answer is put into the document question by code, not by the model."""
import pytest

from app.graph import chain
from app.graph.build import build_graph, run
from app.graph.router import Route, parse_split
from app.rag.baseline import Answer, Citation, Hit
from app.sql.tool import SqlResult
from eval.multihop_eval import load_cases, score

AMOVA, KAF = "Amova Singapore Dividend Equity Fund", "KAF Bond Fund"
INSTRUMENTS = [AMOVA, KAF, "CHF Cash"]


def rows(*rows, columns=("client", "fund", "value")):
    return SqlResult(question="q", sql="SELECT 1", columns=list(columns), rows=list(rows))


# ---------- reading the link out of the database answer ----------

def test_the_fund_is_taken_from_the_rows_and_never_a_client_name():
    assert chain.find_links(rows(("Client Hazel", AMOVA, 1289000.0)), INSTRUMENTS) == [AMOVA]
    assert chain.find_links(rows(("Client Hazel", "x", 1.0)), INSTRUMENTS) == []


def test_several_funds_are_kept_once_each_in_order_and_capped():
    assert chain.find_links(rows(("a", KAF, 1), ("a", AMOVA, 2), ("b", KAF, 3)), INSTRUMENTS) == [KAF, AMOVA]
    many = [f"Fund {i}" for i in range(9)]
    assert len(chain.find_links(rows(*[("a", f, 1) for f in many]), many)) == chain.MAX_LINKS


def test_a_failed_or_empty_query_gives_no_link():
    assert chain.find_links(SqlResult(question="q", error="NO_QUERY"), INSTRUMENTS) == []
    assert chain.find_links(rows(), INSTRUMENTS) == []


def test_a_risk_profile_can_be_the_link():
    assert chain.find_links(rows(("Client Birch", "Conservative", 1)), INSTRUMENTS) == ["Conservative"]


def test_only_holdings_with_a_document_are_searched():
    assert chain.has_document(AMOVA) and chain.has_document("Conservative")
    assert not chain.has_document("CHF Cash")


def test_merged_answers_keep_each_marker_pointing_at_its_own_source():
    def answer(text, file):
        hits = [Hit("t", file, 1, 0.1), Hit("t", file, 2, 0.1)]
        return Answer(text=text, citations=[Citation(file, 2, "s")], hits=hits)

    merged = chain.merge([(KAF, answer("0.40% [2]", "k.pdf")), (AMOVA, answer("1.25% [1][2]", "a.pdf"))])
    assert merged.text == f"{KAF}: 0.40% [2]\n{AMOVA}: 1.25% [3][4]"
    assert merged.hits[2].file == "a.pdf" and [c.file for c in merged.citations] == ["k.pdf", "a.pdf"]


# ---------- the graph ----------

def tools(sql_result, docs_question=f"What is the fee of {chain.PLACEHOLDER}?"):
    calls = []

    def docs_tool(question, emit=None):
        calls.append(question)
        if emit:
            emit({"type": "step", "step": "retrieve"})
            emit({"type": "token", "text": "1.25% [1]"})
        return Answer(text="1.25% [1]", citations=[Citation("a.pdf", 1, "s")], hits=[Hit("t", "a.pdf", 1, 0.1)])

    def sql_tool(question):
        calls.append("sql")
        return sql_result

    return calls, {"classify": lambda q: Route("both", "test"), "docs_tool": docs_tool, "sql_tool": sql_tool,
                   "split": lambda q: (docs_question, "Which fund?"), "instruments": lambda: INSTRUMENTS}


def test_the_database_runs_first_and_its_answer_goes_into_the_document_question():
    calls, t = tools(rows(("Client Hazel", AMOVA, 1.0)))
    state = run("q", **t)
    assert calls == ["sql", f"What is the fee of {AMOVA}?"]
    assert [s["step"] for s in state["steps"]] == ["route", "split", "sql", "link", "docs", "synthesis"]
    assert "1.25%" in state["response"].text and AMOVA in state["response"].text


def test_independent_parts_keep_the_old_order():
    calls, t = tools(rows(("Client Hazel", AMOVA, 1.0)), docs_question="What does ESMA say?")
    run("q", **t)
    assert calls == ["What does ESMA say?", "sql"]


def test_several_links_are_searched_one_by_one():
    calls, t = tools(rows(("a", KAF, 1), ("a", AMOVA, 1)))
    state = run("q", **t)
    assert calls == ["sql", f"What is the fee of {KAF}?", f"What is the fee of {AMOVA}?"]
    assert f"{KAF}: 1.25% [1]" in state["docs"].text and f"{AMOVA}: 1.25% [2]" in state["docs"].text


@pytest.mark.parametrize("result, words", [
    (rows(("Client Alder", "CHF Cash", 1.0)), "CHF Cash"),
    (rows(), "database"),
    (SqlResult(question="q", error="NO_QUERY"), "database"),
])
def test_without_a_usable_link_the_documents_are_not_searched(result, words):
    calls, t = tools(result)
    state = run("q", **t)
    assert calls == ["sql"] and words in state["docs"].text and state["docs"].citations == []


def test_the_user_sees_the_link_step_and_never_the_placeholder():
    for result in (rows(("a", AMOVA, 1)), rows(("a", KAF, 1), ("a", AMOVA, 1)), rows()):
        _, t = tools(result)
        events = list(build_graph(**t).stream({"question": "q", "steps": []}, stream_mode="custom"))
        assert any(e.get("step") == "link" for e in events)
        text = "".join(e["text"] for e in events if e["type"] == "token")
        assert text and chain.PLACEHOLDER not in text
        assert {e["type"] for e in events} <= {"step", "token", "citation", "sql"}


def test_a_split_with_the_placeholder_is_read():
    raw = '{"sql": "Which fund?", "docs": "What is the fee of <RESULT>?"}'
    assert parse_split(raw, "q") == ("What is the fee of <RESULT>?", "Which fund?")


# ---------- the evaluation ----------

def test_multihop_cases_are_well_formed_and_the_two_sets_do_not_overlap():
    a, b = load_cases(), load_cases("multihop_holdout")
    assert len(a) >= 10 and len(b) >= 8
    assert not {c["question"] for c in a} & {c["question"] for c in b}
    assert all(bool(c["links"]) == bool(c["docs_keys"]) for c in a + b)


def test_multihop_scoring_needs_the_right_link_and_the_right_fact():
    case = {"links": [AMOVA], "docs_keys": ["1.25%"]}
    assert score(case, [AMOVA], "It is 1.25% [1]")["ok"]
    assert not score(case, [KAF], "It is 1.25% [1]")["ok"]  # right figure, wrong fund
    assert not score(case, [AMOVA], "not found")["ok"]
    trick = {"links": [], "docs_keys": []}
    assert score(trick, [], "No document covers CHF Cash.")["ok"] and not score(trick, [], "It is 1.80%")["ok"]
