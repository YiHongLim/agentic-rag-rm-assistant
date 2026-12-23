"""Baseline (non-agentic) RAG: retrieve top-k chunks once, ask the LLM once, cite file + page.

This is the control for the eval table: no grading, no rewriting, no retries.
All LLM calls go through app/llm.py.

Run:  python -m app.rag.baseline "What does ESMA say about client risk tolerance?"
"""
from __future__ import annotations

import argparse
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from app import llm
from app.ingest.index import DEFAULT_DB_DIR, get_collection
from app.ingest.titles import source_label, without_title

TOP_K = 10  # passages read per search; with 5, facts ranked 6th to 10th were missed
SNIPPET_CHARS = 200
NOT_FOUND = "I could not find this in the provided documents."

SYSTEM_PROMPT = f"""You are an assistant for private banking relationship managers.
Answer the question using ONLY the numbered sources provided. Do not use outside knowledge.
Cite the sources you used with only their numbers in square brackets, for example [1] or [2][3]. Never put page numbers or other words inside the brackets.
If the sources do not contain the answer, reply exactly: {NOT_FOUND}
Do not give personalised investment advice or recommend buying or selling anything; say that you cannot advise and explain the relevant rules from the sources instead.
Keep the answer short and factual."""


@dataclass(frozen=True)
class Hit:
    text: str
    file: str
    page: int
    distance: float


@dataclass(frozen=True)
class Citation:
    file: str
    page: int
    snippet: str


@dataclass
class Answer:
    text: str
    citations: list[Citation] = field(default_factory=list)
    hits: list[Hit] = field(default_factory=list)
    trace: list[dict] = field(default_factory=list)  # steps taken (agentic loop); empty for the baseline


Retriever = Callable[[str, int], list[Hit]]


def retrieve(
    question: str, k: int = TOP_K, persist_dir: str | Path = DEFAULT_DB_DIR
) -> list[Hit]:
    """Top-k chunks by embedding similarity (smaller distance = closer)."""
    if k < 1:
        raise ValueError("k must be at least 1")
    col = get_collection(persist_dir)
    total = col.count()
    if total == 0:
        return []
    res = col.query(query_texts=[question], n_results=min(k, total))
    return [
        Hit(text=doc, file=meta["file"], page=int(meta["page"]), distance=float(dist))
        for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
    ]


def build_prompt(question: str, hits: list[Hit]) -> tuple[str, str]:
    """Return (system, user) prompts with the sources numbered from 1."""
    sources = "\n\n".join(
        f"[{i}] {source_label(h.file, h.page)}\n{h.text}" for i, h in enumerate(hits, start=1)
    )
    user = f"Sources:\n\n{sources}\n\nQuestion: {question}\n\nAnswer (cite sources like [1]):"
    return SYSTEM_PROMPT, user


def _snippet(text: str) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= SNIPPET_CHARS else flat[:SNIPPET_CHARS].rstrip() + "…"


def extract_citations(text: str, hits: list[Hit]) -> list[Citation]:
    """Map [n] / [n, m] markers in the answer to sources. Unknown numbers are ignored."""
    seen: list[int] = []
    # Leading source numbers of a bracket group; anything after them ("page 23") is ignored.
    for group in re.findall(r"\[\s*(\d+(?:\s*,\s*\d+)*)\b[^\]]*\]", text):
        for part in group.split(","):
            part = part.strip()
            if part.isdigit():
                n = int(part)
                if 1 <= n <= len(hits) and n not in seen:
                    seen.append(n)
    return [
        Citation(file=h.file, page=h.page, snippet=_snippet(without_title(h.file, h.text)))
        for h in (hits[n - 1] for n in seen)
    ]


def answer(
    question: str,
    k: int = TOP_K,
    retriever: Retriever | None = None,
    persist_dir: str | Path = DEFAULT_DB_DIR,
) -> Answer:
    """One retrieval, one LLM call. Citations are only the sources the model actually cited."""
    if retriever is None:
        hits = retrieve(question, k, persist_dir)
    else:
        hits = retriever(question, k)
    if not hits:
        return Answer(text=NOT_FOUND, citations=[], hits=[])

    system, user = build_prompt(question, hits)
    text = llm.complete(user, system=system, temperature=0, max_tokens=700).strip()
    return Answer(text=text, citations=extract_citations(text, hits), hits=hits)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ask the baseline RAG a question.")
    parser.add_argument("question")
    parser.add_argument("--k", type=int, default=TOP_K)
    args = parser.parse_args()

    result = answer(args.question, k=args.k)
    print(result.text)
    if result.citations:
        print("\nSources:")
        for c in result.citations:
            print(f"  - {c.file}, page {c.page}: {c.snippet}")
    else:
        print("\n(no sources cited)")
