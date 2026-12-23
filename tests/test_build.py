"""The graph is tested with fake tools, so only the wiring is under test."""
import pytest

from app.graph import synthesis
from app.graph.build import build_graph, run
from app.graph.router import Route
from app.rag.baseline import Answer, Citation
from app.sql.tool import SqlResult


@pytest.fixture(autouse=True)
def simple_combine(monkeypatch):
    """Wiring tests must not depend on how combine() words its output."""
    monkeypatch.setattr(synthesis, "combine", lambda docs_text, sql: f"{docs_text}|{sql.as_text()}")


class Calls(list):
    """The tools called, in order; .asked holds the question each tool received."""

    def __init__(self):
        super().__init__()
        self.asked = {}


def fake_tools(route: str, advice: bool = False):
    calls = Calls()

    def docs_tool(question, emit=None):
        calls.append("docs")
        calls.asked["docs"] = question
        if emit:  # like the real tool: report a step, then stream the answer
            emit({"type": "step", "step": "retrieve"})
            emit({"type": "token", "text": "from "})
            emit({"type": "token", "text": "docs"})
        return Answer(text="from docs", citations=[Citation("a.pdf", 2, "snippet")])

    def sql_tool(question):
        calls.append("sql")
        calls.asked["sql"] = question
        return SqlResult(question=question, sql="SELECT 1", columns=["n"], rows=[(1,)])

    def split(question):
        calls.append("split")
        return "the documents part", "the data part"  # (docs question, sql question)

    tools = {
        "classify": lambda q: Route(route, "test", advice=advice),
        "docs_tool": docs_tool,
        "sql_tool": sql_tool,
        "split": split,
    }
    return calls, tools


@pytest.mark.parametrize(
    "route, expected_calls",
    [("docs", ["docs"]), ("sql", ["sql"]), ("both", ["split", "docs", "sql"]), ("out_of_scope", [])],
)
def test_each_route_calls_only_its_tools(route, expected_calls):
    calls, tools = fake_tools(route)
    state = run("q", **tools)
    assert calls == expected_calls
    assert state["response"].route == route


def test_both_sends_each_tool_only_its_own_part_of_the_question():
    calls, tools = fake_tools("both")
    run("the whole question", **tools)
    assert calls.asked == {"docs": "the documents part", "sql": "the data part"}


def test_single_tool_routes_keep_the_original_question():
    for route, tool in (("docs", "docs"), ("sql", "sql")):
        calls, tools = fake_tools(route)
        run("the whole question", **tools)
        assert calls.asked == {tool: "the whole question"}


def test_steps_record_the_path_taken():
    _, tools = fake_tools("both")
    state = run("q", **tools)
    assert [s["step"] for s in state["steps"]] == ["route", "split", "docs", "sql", "synthesis"]


def test_the_split_is_reported_as_a_step_event():
    events = stream_events("both")
    split = next(e for e in events if e["type"] == "step" and e["step"] == "split")
    assert split["docs_question"] == "the documents part" and split["sql_question"] == "the data part"
    steps = [e["step"] for e in events if e["type"] == "step"]
    assert steps.index("route") < steps.index("split")


def stream_events(route: str, advice: bool = False) -> list[dict]:
    _, tools = fake_tools(route, advice)
    graph = build_graph(**tools)
    chunks = graph.stream({"question": "q", "steps": []}, stream_mode="custom")
    return list(chunks)


def test_both_route_streams_steps_then_tokens_then_sql_then_citations():
    events = stream_events("both")
    kinds = [e["type"] for e in events]
    assert kinds[0] == "step" and events[0]["step"] == "route"
    assert kinds.index("token") < kinds.index("sql") < kinds.index("citation")
    assert "".join(e["text"] for e in events if e["type"] == "token") == "from docs"  # not repeated at the end
    sql = next(e for e in events if e["type"] == "sql")
    assert sql["sql"] == "SELECT 1" and sql["columns"] == ["n"] and sql["rows"] == [[1]]
    cite = next(e for e in events if e["type"] == "citation")
    assert (cite["file"], cite["page"]) == ("a.pdf", 2)


def test_sql_route_sends_the_rendered_rows_as_a_token():
    events = stream_events("sql")
    assert [e["type"] for e in events if e["type"] in ("sql", "token")] == ["sql", "token"]
    assert next(e for e in events if e["type"] == "token")["text"] == "n\n1"


def test_decline_is_sent_as_a_token_with_no_tool_events():
    events = stream_events("out_of_scope", advice=True)
    assert [e["type"] for e in events] == ["step", "token"]
    assert events[1]["text"] == synthesis.ADVICE_DECLINE


def test_event_types_are_only_those_the_contract_allows():
    for route in ("docs", "sql", "both", "out_of_scope"):
        assert {e["type"] for e in stream_events(route)} <= {"step", "token", "citation", "sql"}


def test_advice_reaches_the_advice_decline():
    calls, tools = fake_tools("out_of_scope", advice=True)
    state = run("q", **tools)
    assert calls == []
    assert state["response"].text == synthesis.ADVICE_DECLINE
