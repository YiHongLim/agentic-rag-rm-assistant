"""Agentic RAG: hybrid retrieve -> rerank -> grade -> (rewrite and retry, at most MAX_RETRIES times) -> answer with citations.

The differences from the baseline are the search, the reranker and the loop; the final answer step is shared.

Run:  python -m app.rag.agentic "What does ESMA say about client risk tolerance?"
"""
from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

from app import llm
from app.ingest.index import DEFAULT_DB_DIR
from app.rag.baseline import NOT_FOUND, TOP_K, Answer, Hit, build_prompt, extract_citations
from app.rag.grader import grade, rewrite_query
from app.rag.reranker import POOL, rerank
from app.rag.retrievers import hybrid_retrieve

MAX_RETRIES = 2  # CLAUDE.md: agentic retry loop capped at 2

Retriever = Callable[[str, int], list[Hit]]
Reranker = Callable[[str, list[Hit], int], list[int]]  # positions of the best passages, best first
Emit = Callable[[dict], None]  # receives {"type": "step", ...} and {"type": "token", "text": ...}


def _normalise(query: str) -> str:
    return " ".join(query.lower().split())


def answer(
    question: str,
    k: int = TOP_K,
    retriever: Retriever | None = None,
    persist_dir: str | Path = DEFAULT_DB_DIR,
    refuse_if_insufficient: bool = False,
    emit: Emit | None = None,
    reranker: Reranker | None = None,
) -> Answer:
    """Retrieve, grade, rewrite and retry (cap MAX_RETRIES), then answer from the last retrieval.

    If the grader never accepts the sources, we still answer from the last ones by default (the
    answer prompt may reply NOT_FOUND itself); refuse_if_insufficient=True returns NOT_FOUND instead.

    The default search is reranked: POOL passages are found and the best k kept. With your own retriever, pass
    a reranker too if you want one.

    emit (optional) is called with each step as it happens, then with each token of the answer,
    which is then streamed from the model instead of fetched in one piece.
    """
    if retriever is None:
        retriever = lambda q, n: hybrid_retrieve(q, n, persist_dir)  # noqa: E731
        reranker = reranker or rerank

    trace: list[dict] = []

    def note(step: dict) -> None:
        trace.append(step)
        if emit:
            emit({"type": "step", **step})

    query = question
    tried = [question]
    hits: list[Hit] = []
    sufficient = False
    for attempt in range(MAX_RETRIES + 1):
        hits = retriever(query, max(POOL, k) if reranker else k)
        note({"step": "retrieve", "query": query, "attempt": attempt, "pages": [(h.file, h.page) for h in hits]})
        if not hits:
            return Answer(text=NOT_FOUND, citations=[], hits=[], trace=trace)
        if reranker:
            order = reranker(question, hits, k)  # sorted by the user's question, not by the rewritten search words
            note({"step": "rerank", "order": order, "candidates": len(hits)})
            hits = [hits[i] for i in order]
        sufficient = grade(question, hits)
        note({"step": "grade", "sufficient": sufficient})
        if sufficient or attempt == MAX_RETRIES:
            break
        query = rewrite_query(question, hits, tried)
        if _normalise(query) in {_normalise(q) for q in tried}:
            # The rewriter gave nothing new; searching the same words again would waste a retry.
            note({"step": "rewrite_repeated", "query": query})
            break
        tried.append(query)
        note({"step": "rewrite", "query": query})

    if not sufficient and refuse_if_insufficient:
        note({"step": "answer", "refused": True})
        return Answer(text=NOT_FOUND, citations=[], hits=hits, trace=trace)

    system, user = build_prompt(question, hits)
    note({"step": "answer", "refused": False})
    if emit:
        chunks: list[str] = []
        for chunk in llm.stream(user, system=system, temperature=0, max_tokens=700):
            chunks.append(chunk)
            emit({"type": "token", "text": chunk})
        text = "".join(chunks).strip()
    else:
        text = llm.complete(user, system=system, temperature=0, max_tokens=700).strip()
    return Answer(text=text, citations=extract_citations(text, hits), hits=hits, trace=trace)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ask the agentic RAG a question.")
    parser.add_argument("question")
    parser.add_argument("--k", type=int, default=TOP_K)
    args = parser.parse_args()

    result = answer(args.question, k=args.k)
    for step in result.trace:
        print("  *", step)
    print("\n" + result.text)
    for c in result.citations:
        print(f"  - {c.file}, page {c.page}: {c.snippet}")
