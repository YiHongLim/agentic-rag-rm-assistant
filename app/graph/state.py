"""What flows through the graph. Each node returns only the keys it changes."""
from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from app.graph.router import Route
from app.graph.synthesis import Response
from app.rag.baseline import Answer
from app.sql.tool import SqlResult


class GraphState(TypedDict, total=False):
    question: str
    route: Route
    docs_question: str  # the part of a "both" question sent to the documents (else the whole question)
    sql_question: str  # the part sent to the database
    links: list[str]  # multi-hop only: the funds named by the database, to search the documents for
    missing: list[str]  # multi-hop only: named by the database, but no document covers them
    docs: Answer
    sql: SqlResult
    response: Response
    streamed: bool  # True if the docs step already streamed the answer text token by token
    steps: Annotated[list[dict], operator.add]  # appended to by every node, never overwritten
