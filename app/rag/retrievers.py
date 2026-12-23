"""Hybrid retrieval: embedding search + BM25 keyword search, fused with reciprocal rank fusion.

Embeddings are good at meaning, BM25 at exact terms (fund names, "RM1,000", "KBF").
Hit.distance for hybrid results is the negative fused score (smaller = better, like cosine distance).
"""
from __future__ import annotations

import re
from pathlib import Path

from rank_bm25 import BM25Okapi

from app.ingest.index import DEFAULT_DB_DIR, get_collection
from app.rag.baseline import TOP_K, Hit

RRF_K = 60
POOL = 20  # candidates taken from each retriever before fusing

# persist_dir -> (chunk count, ids, hits, bm25); rebuilt when the chunk count changes
_BM25_CACHE: dict[str, tuple[int, list[str], list[Hit], BM25Okapi]] = {}


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def rrf_fuse(rankings: list[list[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    """Reciprocal rank fusion: score = sum 1/(k + rank). Returns (key, score), best first."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, key in enumerate(ranking, start=1):
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


def _bm25_index(persist_dir: str | Path):
    col = get_collection(persist_dir)
    count = col.count()
    key = str(Path(persist_dir).resolve())
    cached = _BM25_CACHE.get(key)
    if cached and cached[0] == count:
        return cached[1:]
    data = col.get(include=["documents", "metadatas"])
    ids = list(data["ids"])
    hits = [
        Hit(text=doc, file=meta["file"], page=int(meta["page"]), distance=0.0)
        for doc, meta in zip(data["documents"], data["metadatas"])
    ]
    bm25 = BM25Okapi([tokenize(h.text) or ["_"] for h in hits])
    _BM25_CACHE[key] = (count, ids, hits, bm25)
    return ids, hits, bm25


def hybrid_retrieve(
    question: str, k: int = TOP_K, persist_dir: str | Path = DEFAULT_DB_DIR, pool: int = POOL
) -> list[Hit]:
    if k < 1:
        raise ValueError("k must be at least 1")
    pool = max(pool, k)
    col = get_collection(persist_dir)
    total = col.count()
    if total == 0:
        return []

    ids, hits, bm25 = _bm25_index(persist_dir)
    by_id = dict(zip(ids, hits))

    vec = col.query(query_texts=[question], n_results=min(pool, total))
    vector_ranking = list(vec["ids"][0])

    scores = bm25.get_scores(tokenize(question))
    order = sorted(range(len(ids)), key=lambda i: scores[i], reverse=True)
    bm25_ranking = [ids[i] for i in order[:pool] if scores[i] > 0]

    fused = rrf_fuse([vector_ranking, bm25_ranking])[:k]
    return [Hit(text=by_id[i].text, file=by_id[i].file, page=by_id[i].page, distance=-score) for i, score in fused]
