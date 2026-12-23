"""Multi-hop questions: the documents part needs something only the database knows.

"What is the management fee of the fund Client Hazel holds the most of?" is split into
    sql:  Which fund does Client Hazel hold the most of?
    docs: What is the management fee of <RESULT>?
The database runs first. Code, not a model, then reads the fund from the returned rows and puts it in place of
<RESULT>. Only instrument names and risk profiles can be linked, so a client's name never reaches the document search.
"""
from __future__ import annotations

import re

from app.ingest.titles import TITLES
from app.rag.baseline import Answer
from app.sql import tool
from app.sql.schema import RISK_PROFILES
from app.sql.tool import SqlResult

PLACEHOLDER = "<RESULT>"
MAX_LINKS = 4  # each one is a full document search
NO_LINK = "I did not search the documents, because the database did not return a fund or risk profile to look up."


def is_chained(docs_question: str) -> bool:
    return PLACEHOLDER in docs_question


def instrument_names() -> list[str]:
    return [row[0] for row in tool.execute("SELECT name FROM instruments")[1]]


def find_links(result: SqlResult, instruments: list[str]) -> list[str]:
    """The instruments (or else the risk profiles) in the rows, in order, without repeats."""
    if not result.ok:
        return []
    cells = list(dict.fromkeys(c for row in result.rows for c in row if isinstance(c, str)))
    links = [c for c in cells if c in instruments] or [c for c in cells if c in RISK_PROFILES]
    return links[:MAX_LINKS]


def has_document(link: str) -> bool:
    """A holding needs its own factsheet; a risk profile is a general term that any document may cover."""
    return link in RISK_PROFILES or any(title.startswith(link) for title in TITLES.values())


def no_document(link: str) -> str:
    return f"None of my documents covers {link}."


def merge(parts: list[tuple[str, Answer]]) -> Answer:
    """One line per link. Source markers are renumbered, so [1] of the second answer does not mean the first's [1]."""
    merged = Answer(text="")
    lines = []
    for link, answer in parts:
        offset = len(merged.hits)
        text = re.sub(r"\[(\d+(?:\s*,\s*\d+)*)\]",
                      lambda m: "[" + ", ".join(str(int(n) + offset) for n in m.group(1).split(",")) + "]", answer.text)
        lines.append(f"{link}: {text}")
        merged.citations += answer.citations
        merged.hits += answer.hits
        merged.trace += answer.trace
    merged.text = "\n".join(lines)
    return merged
