"""Retrieval grader and query rewriter for the agentic loop. All LLM calls go through app/llm.py."""
from __future__ import annotations

import json
import re

from app import llm
from app.ingest.titles import source_label
from app.rag.baseline import Hit

CHUNK_CHARS = 1000  # more than any whole passage (longest: 865); a cut can hide the fact and reject a good search

GRADE_SYSTEM = """You check whether retrieved sources are sufficient to answer a question.
Reply with JSON only: {"sufficient": true} if the sources contain the specific facts needed to answer,
or {"sufficient": false} if they are off-topic, from the wrong document, or miss the needed fact.
Be strict: related background is not enough."""

REWRITE_SYSTEM = """You rewrite search queries for a document search over banking regulation, fund factsheets and economic reports.
The previous search did not return the needed information. Write ONE better search query: keep the key names, numbers and
technical terms from the question, add likely synonyms or the wording a document would use. Reply with the query only."""


def _format_sources(hits: list[Hit]) -> str:
    return "\n\n".join(
        f"[{i}] {source_label(h.file, h.page)}\n{h.text[:CHUNK_CHARS]}" for i, h in enumerate(hits, start=1)
    )


def parse_grade(raw: str) -> bool:
    """Read the grader's verdict. Unreadable output counts as sufficient (fail open, so we still answer)."""
    match = re.search(r"\{.*?\}", raw, re.DOTALL)
    if match:
        try:
            value = json.loads(match.group(0)).get("sufficient")
            if isinstance(value, bool):
                return value
        except (json.JSONDecodeError, AttributeError):
            pass
    first = raw.strip().lower()
    if first.startswith("no"):
        return False
    return True


def grade(question: str, hits: list[Hit]) -> bool:
    prompt = f"Question: {question}\n\nSources:\n\n{_format_sources(hits)}\n\nAre the sources sufficient? JSON only:"
    raw = llm.complete(prompt, system=GRADE_SYSTEM, temperature=0, max_tokens=60)
    return parse_grade(raw)


def clean_query(raw: str) -> str:
    """Plain search words only: no quote marks and no OR/AND operators (the search engines ignore them)."""
    text = raw.replace('"', " ").replace("“", " ").replace("”", " ")
    text = re.sub(r"\b(?:OR|AND)\b", " ", text)
    return " ".join(text.split()).strip("'").strip()


def rewrite_query(question: str, hits: list[Hit], tried: list[str] | tuple[str, ...] = ()) -> str:
    """One better search query. `tried` are the queries already used, which must not be repeated."""
    seen = "; ".join(sorted({f"{h.file} p{h.page}" for h in hits})) or "nothing"
    prompt = f"Original question: {question}\nPrevious search returned: {seen}\n"
    if tried:
        listed = "\n".join(f"- {q}" for q in tried)
        prompt += f"Queries already tried (do not repeat them, change the wording):\n{listed}\n"
    prompt += "\nBetter search query:"
    raw = llm.complete(prompt, system=REWRITE_SYSTEM, temperature=0, max_tokens=60)
    lines = [clean_query(ln) for ln in raw.strip().splitlines() if ln.strip()]
    lines = [ln for ln in lines if ln]
    return lines[0] if lines else question
