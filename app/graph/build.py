"""The LangGraph wiring: route -> docs and/or sql -> synthesis.

    docs:         route -> docs -> synthesis
    sql:          route -> sql -> synthesis
    both:         route -> split -> docs -> sql -> synthesis   (each tool gets only its part of the question)
    multi-hop:    route -> split -> sql -> link -> docs -> synthesis   (the documents part needs the database answer)
    out_of_scope: route -> synthesis

Needs LangGraph, so on this machine run it from WSL:
    python -m app.graph.build "Which five clients have the highest AUM?"
"""
from __future__ import annotations

import argparse
from collections.abc import Callable

from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph

from app.graph import chain, router, synthesis
from app.graph.state import GraphState
from app.rag import agentic
from app.rag.baseline import Answer
from app.sql import tool
from app.sql.tool import SqlResult


def build_graph(
    classify: Callable[[str], router.Route] = router.classify,
    docs_tool: Callable[[str], Answer] = agentic.answer,
    sql_tool: Callable[[str], SqlResult] = tool.ask,
    split: Callable[[str], tuple[str, str]] = router.split_question,
    instruments: Callable[[], list[str]] = chain.instrument_names,
):
    """The tools are parameters so tests can pass fakes."""

    # Nodes also send small events to get_stream_writer(); they are only delivered when the graph is run
    # with stream_mode="custom" (the API does this), and ignored by invoke().

    def route_node(state: GraphState) -> dict:
        route = classify(state["question"])
        step = {"step": "route", "route": route.route, "reason": route.reason}
        get_stream_writer()({"type": "step", **step})
        return {"route": route, "steps": [step]}

    def split_node(state: GraphState) -> dict:
        docs_question, sql_question = split(state["question"])
        step = {"step": "split", "docs_question": docs_question, "sql_question": sql_question}
        get_stream_writer()({"type": "step", **step})
        return {"docs_question": docs_question, "sql_question": sql_question, "steps": [step]}

    def link_node(state: GraphState) -> dict:
        """Multi-hop: which funds did the database name, and which of them have a document?"""
        values = chain.find_links(state["sql"], instruments())
        links = [v for v in values if chain.has_document(v)]
        missing = [v for v in values if v not in links]
        step = {"step": "link", "values": links, "missing": missing}
        get_stream_writer()({"type": "step", **step})
        if links:
            return {"links": links, "missing": missing, "steps": [step]}
        text = "\n".join(map(chain.no_document, missing)) or chain.NO_LINK
        return {"links": [], "missing": missing, "docs": Answer(text=text), "steps": [step]}

    def linked_docs(state: GraphState) -> dict:
        """One document search per linked fund."""
        writer = get_stream_writer()

        def steps_only(event: dict) -> None:  # the text is sent once at the end, after the markers are renumbered
            if event["type"] != "token":
                writer(event)

        parts = [(link, docs_tool(state["docs_question"].replace(chain.PLACEHOLDER, link), emit=steps_only))
                 for link in state["links"]]
        docs = chain.merge(parts)
        docs.text = "\n".join([docs.text, *map(chain.no_document, state["missing"])])
        return {"docs": docs, "steps": [{"step": "docs", "trace": docs.trace}]}

    def docs_node(state: GraphState) -> dict:
        if state.get("links"):
            return linked_docs(state)
        writer = get_stream_writer()
        tokens: list[str] = []

        def emit(event: dict) -> None:
            if event["type"] == "token":
                tokens.append(event["text"])
            writer(event)

        docs = docs_tool(state.get("docs_question", state["question"]), emit=emit)
        return {"docs": docs, "streamed": bool(tokens), "steps": [{"step": "docs", "trace": docs.trace}]}

    def sql_node(state: GraphState) -> dict:
        writer = get_stream_writer()
        result = sql_tool(state.get("sql_question", state["question"]))
        writer({"type": "step", "step": "sql", "query": result.sql, "attempts": len(result.attempts)})
        if result.ok:
            writer({"type": "sql", "sql": result.sql, "columns": result.columns, "rows": [list(r) for r in result.rows]})
        return {"sql": result, "steps": [{"step": "sql", "query": result.sql, "attempts": len(result.attempts)}]}

    def synthesis_node(state: GraphState) -> dict:
        writer = get_stream_writer()
        response = synthesis.synthesize(state["route"], state.get("docs"), state.get("sql"))
        for c in response.citations:
            writer({"type": "citation", "file": c.file, "page": c.page, "snippet": c.snippet})
        if not state.get("streamed"):  # nothing was streamed yet (SQL, decline, nothing found): send the text now
            writer({"type": "token", "text": response.text})
        return {"response": response, "steps": [{"step": "synthesis"}]}

    def after_route(state: GraphState) -> str:
        return {"docs": "docs", "both": "split", "sql": "sql"}.get(state["route"].route, "synthesis")

    def chained(state: GraphState) -> bool:
        return chain.is_chained(state.get("docs_question", ""))

    def after_split(state: GraphState) -> str:
        return "sql" if chained(state) else "docs"

    def after_docs(state: GraphState) -> str:
        return "sql" if state["route"].route == "both" and not chained(state) else "synthesis"

    def after_sql(state: GraphState) -> str:
        return "link" if chained(state) else "synthesis"

    def after_link(state: GraphState) -> str:
        return "docs" if state["links"] else "synthesis"

    graph = StateGraph(GraphState)
    graph.add_node("route_question", route_node)  # node names must differ from state keys
    graph.add_node("split_question", split_node)
    graph.add_node("search_docs", docs_node)
    graph.add_node("query_sql", sql_node)
    graph.add_node("link_answer", link_node)
    graph.add_node("synthesis", synthesis_node)
    targets = {"docs": "search_docs", "sql": "query_sql", "link": "link_answer", "synthesis": "synthesis"}
    graph.add_edge(START, "route_question")
    graph.add_conditional_edges("route_question", after_route, {**targets, "split": "split_question"})
    graph.add_conditional_edges("split_question", after_split, {k: targets[k] for k in ("docs", "sql")})
    graph.add_conditional_edges("search_docs", after_docs, {k: targets[k] for k in ("sql", "synthesis")})
    graph.add_conditional_edges("query_sql", after_sql, {k: targets[k] for k in ("link", "synthesis")})
    graph.add_conditional_edges("link_answer", after_link, {k: targets[k] for k in ("docs", "synthesis")})
    graph.add_edge("synthesis", END)
    return graph.compile()


def run(question: str, **tools) -> GraphState:
    return build_graph(**tools).invoke({"question": question, "steps": []})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ask the RM assistant a question.")
    parser.add_argument("question")
    args = parser.parse_args()

    final = run(args.question)
    for step in final["steps"]:
        print("  *", step["step"], step.get("route", ""))
    response = final["response"]
    print("\n" + response.text)
    for c in response.citations:
        print(f"  - {c.file}, page {c.page}: {c.snippet}")
    if response.sql:
        print(f"\nSQL: {response.sql}")
