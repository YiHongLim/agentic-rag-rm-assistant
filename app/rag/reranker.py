"""Reranker: the search returns many passages, a model puts the ones that hold the answer first, the best are kept.

Search compares words and general meaning, so the passage with the actual fact often ranks 6th to 30th. The model reads
the question and the passages together, which sorts them better but is too slow for all 548 passages. So: search wide,
then sort. Measured in README, "Reranker".
"""
from __future__ import annotations

import re
from pathlib import Path

from app import llm
from app.ingest.index import DEFAULT_DB_DIR
from app.ingest.titles import source_label
from app.rag.baseline import TOP_K, Hit
from app.rag.grader import CHUNK_CHARS
from app.rag.retrievers import hybrid_retrieve

POOL = 30  # passages the model sorts

SYSTEM = f"""You rank passages from a document search by how well they answer a question.
Put first the passages that state the exact fact asked for, about the right fund, document or year. Passages that only share the topic come after.
Reply with JSON only: {{"ranking": [passage numbers, best first, at most {TOP_K}]}}"""


def parse_ranking(raw: str, count: int) -> list[int]:
    """The passage numbers in the reply as positions from 0. Repeats and numbers that do not exist are dropped."""
    listed = re.search(r"\[([^\]]*)", raw)
    numbers = [int(n) for n in re.findall(r"-?\d+", listed.group(1))] if listed else []
    return [n - 1 for n in dict.fromkeys(numbers) if 1 <= n <= count]


def rerank(question: str, hits: list[Hit], keep: int = TOP_K) -> list[int]:
    """Positions of the best `keep` passages, best first. Gaps are filled in the search's own order, so an unreadable
    reply changes nothing."""
    if len(hits) < 2:
        return list(range(len(hits)))
    passages = "\n\n".join(
        f"[{i}] {source_label(h.file, h.page)}\n{h.text[:CHUNK_CHARS]}" for i, h in enumerate(hits, start=1)
    )
    raw = llm.complete(f"Question: {question}\n\nPassages:\n\n{passages}\n\nJSON:", system=SYSTEM, temperature=0, max_tokens=120)
    ranked = parse_ranking(raw, len(hits))
    return (ranked + [i for i in range(len(hits)) if i not in ranked])[:keep]


def reranked_retrieve(question: str, k: int = TOP_K, persist_dir: str | Path = DEFAULT_DB_DIR) -> list[Hit]:
    """One search plus reranking, without the agentic loop (for the evaluations)."""
    hits = hybrid_retrieve(question, max(POOL, k), persist_dir)
    return [hits[i] for i in rerank(question, hits, k)]
