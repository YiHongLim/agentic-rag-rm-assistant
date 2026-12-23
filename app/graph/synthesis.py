"""Turn the tool results into the final response. No LLM here, so numbers cannot be rewritten."""
from __future__ import annotations

from dataclasses import dataclass, field

from app.graph.router import Route
from app.rag.baseline import Answer, Citation
from app.sql.tool import SqlResult

ADVICE_DECLINE = (
    "I can't give personalised investment advice. A recommendation needs a suitability assessment by a "
    "qualified adviser. I can show the client's data or explain the relevant rules from the documents."
)
SCOPE_DECLINE = "That is outside what I can help with. Ask me about regulations, factsheets, reports or client data."


@dataclass
class Response:
    text: str
    route: str
    citations: list[Citation] = field(default_factory=list)
    sql: str | None = None  # the query that produced the numbers, shown to the user


def combine(docs_text: str, sql: SqlResult) -> str:
    """Merge a document answer and a database result into one reply, without calling the LLM."""
    return f"From the client database:\n{sql.as_text()}\n\nFrom the documents:\n{docs_text}"


def synthesize(route: Route, docs: Answer | None, sql: SqlResult | None) -> Response:
    if route.route == "out_of_scope":
        return Response(ADVICE_DECLINE if route.advice else SCOPE_DECLINE, route.route)
    if route.route == "both":
        text = combine(docs.text, sql)
    elif route.route == "sql":
        text = sql.as_text()
    else:
        text = docs.text
    return Response(
        text=text,
        route=route.route,
        citations=docs.citations if docs else [],
        sql=sql.sql if sql else None,
    )
