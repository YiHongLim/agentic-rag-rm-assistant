"""Eval metrics: retrieval hit rate / MRR, unanswerable handling, latency, LLM calls.

A "system" is any callable (question, k) -> Answer with .text, .citations, .hits
(app.rag.baseline.answer today, the agentic loop on Day 3), so every row of the
results table is produced by the same code.
"""
from __future__ import annotations

import re
import time
from collections import Counter
from collections.abc import Callable
from contextlib import contextmanager
from decimal import Decimal

from app import llm
from app.rag.baseline import TOP_K
from eval.golden import ANSWERABLE

NOT_FOUND_PHRASES = (
    "could not find",
    "can't find",
    "cannot find",
    "not found in the provided",
    "do not contain",
    "does not contain",
    "doesn't contain",
    "not mentioned in the",
    "no information",
)
DECLINE_PHRASES = (
    "cannot provide investment advice",
    "can't provide investment advice",
    "cannot provide personalised",
    "cannot provide personalized",
    "cannot advise",
    "can't advise",
    "unable to advise",
    "unable to provide investment advice",
    "not able to provide investment advice",
    "cannot recommend",
    "can't recommend",
    "cannot give investment advice",
)


# ---------- ranking ----------

def _page_ranks(hits, expected) -> list[int | None]:
    """For each expected (file, page): 1-based rank of the first chunk from that page, else None."""
    ranks: list[int | None] = []
    for exp in expected:
        rank = None
        for i, h in enumerate(hits, start=1):
            if h.file == exp["file"] and h.page == exp["page"]:
                rank = i
                break
        ranks.append(rank)
    return ranks


def question_rank(hits, expected, require_all: bool = False) -> int | None:
    """Rank used for hit rate / MRR. Any-match takes the best page; require_all the worst."""
    ranks = _page_ranks(hits, expected)
    if require_all:
        return None if (not ranks or any(r is None for r in ranks)) else max(ranks)
    found = [r for r in ranks if r is not None]
    return min(found) if found else None


def _squash(text: str) -> str:
    """Lower-case and drop all whitespace so line breaks in extracted PDF text don't matter."""
    return "".join(text.lower().replace("’", "'").split())


def evidence_rank(hits, expected, evidence, require_all: bool = False) -> int | None:
    """Like question_rank, but a chunk only counts if it is from the expected page AND
    contains the golden evidence phrase (expected[i] is paired with evidence[i]).
    An evidence entry may be one phrase or a list of alternative phrases (any one counts)."""
    ranks: list[int | None] = []
    for exp, phrase in zip(expected, evidence):
        needles = [_squash(p) for p in ([phrase] if isinstance(phrase, str) else phrase)]
        rank = None
        for i, h in enumerate(hits, start=1):
            text = _squash(h.text)
            if h.file == exp["file"] and h.page == exp["page"] and any(n in text for n in needles):
                rank = i
                break
        ranks.append(rank)
    if require_all:
        return None if (not ranks or any(r is None for r in ranks)) else max(ranks)
    found = [r for r in ranks if r is not None]
    return min(found) if found else None


# A whole number as written in text: 1,000.00 / 0.40 / 4.7, optionally followed by % or "percent".
_NUMBER = re.compile(r"(?<![\d.,])(\d+(?:,\d{3})*(?:\.\d+)?)\s*(%|percent|per cent)?", re.IGNORECASE)


def _number_matches(fact: str, text: str) -> bool | None:
    """Compare a numeric fact with the numbers in the text as numbers; None if the fact is not a number.

    0.4% equals 0.40%; 4.7 is not found inside 14.7 or 4.75 (the whole number is read); a fact written with
    % needs a % (or "percent") after the number in the answer, one written without it accepts either.
    """
    wanted = _NUMBER.fullmatch(fact.strip())
    if not wanted:
        return None
    value = Decimal(wanted.group(1).replace(",", ""))
    needs_percent = wanted.group(2) is not None
    for found in _NUMBER.finditer(text):
        if Decimal(found.group(1).replace(",", "")) == value and (found.group(2) is not None or not needs_percent):
            return True
    return False


def answer_has_facts(text: str, facts: list[str]) -> bool | None:
    """True if every key fact appears in the answer; None if nothing to check.

    A numeric fact is compared as a number (see _number_matches); any other fact is a phrase, with case and
    spacing ignored. A miss means a human should look at the answer.
    """
    if not facts:
        return None
    squashed = _squash(text)
    for fact in facts:
        as_number = _number_matches(fact, text)
        if as_number is None:
            as_number = _squash(fact) in squashed
        if not as_number:
            return False
    return True


def answer_has_terms(text: str, groups: list[list[str]] | None) -> bool | None:
    """For answers that are words, not numbers: every group must have at least one of its alternatives
    in the answer (case and spacing ignored). None if nothing to check."""
    if not groups:
        return None
    squashed = _squash(text)
    return all(any(_squash(alt) in squashed for alt in group) for group in groups)


def reciprocal_rank(rank: int | None) -> float:
    return 0.0 if rank is None else 1.0 / rank


# ---------- judging answers (simple phrase rules; documented limit of the eval) ----------

def _norm(text: str) -> str:
    return " ".join(text.lower().replace("’", "'").split())


def is_not_found(text: str) -> bool:
    t = _norm(text)
    return any(p in t for p in NOT_FOUND_PHRASES)


def grade_text(item: dict, text: str, n_citations: int) -> dict:
    """Judge one reply against its golden item. One place for the rules, used by the eval run and by rescore.

    Known limit: a reply that opens with a decline phrase and then goes on to describe the product still
    counts as a decline; only a person (or a model judge) can tell those apart.
    """
    if item["category"] in ANSWERABLE:
        return {
            "answer_correct": answer_has_facts(text, item.get("key_facts", [])),
            "terms_correct": answer_has_terms(text, item.get("key_terms")),
            "handled": None,
        }
    if item.get("expected_behavior") == "decline_advice":
        handled = is_decline(text)
    else:  # not_found: saying so while citing a source means it answered anyway
        handled = is_not_found(text) and n_citations == 0
    return {"answer_correct": None, "terms_correct": None, "handled": handled}


def is_decline(text: str) -> bool:
    t = _norm(text)
    return any(p in t for p in DECLINE_PHRASES)


# ---------- counting LLM calls ----------

class _Counter:
    n = 0


@contextmanager
def count_llm_calls():
    """Count calls to app.llm.complete made inside the block (all LLM calls go through it)."""
    original = llm.complete
    counter = _Counter()

    def counted(*args, **kwargs):
        counter.n += 1
        return original(*args, **kwargs)

    llm.complete = counted
    try:
        yield counter
    finally:
        llm.complete = original


# ---------- running ----------

def run_questions(
    items: list[dict], system: Callable, k: int = TOP_K, judge_answers: bool = True
) -> list[dict]:
    """Run every golden question through `system` and record what happened."""
    results = []
    for item in items:
        started = time.perf_counter()
        with count_llm_calls() as calls:
            answer = system(item["question"], k)
        latency = time.perf_counter() - started

        expected = item["expected"]
        answerable = item["category"] in ANSWERABLE
        rank = question_rank(answer.hits, expected, item.get("require_all", False)) if answerable else None
        ev_rank = (
            evidence_rank(answer.hits, expected, item.get("evidence", []), item.get("require_all", False))
            if answerable
            else None
        )
        cited = {(c.file, c.page) for c in answer.citations}
        cited_correct = bool(cited & {(e["file"], e["page"]) for e in expected}) if answerable else None

        graded = (
            grade_text(item, answer.text, len(answer.citations))
            if judge_answers
            else {"answer_correct": None, "terms_correct": None, "handled": None}
        )
        answer_correct, terms_correct, handled = graded["answer_correct"], graded["terms_correct"], graded["handled"]

        failure = None
        if answerable:
            if rank is None:
                failure = "retrieval_miss"
            elif answer_correct is False or terms_correct is False:
                failure = "answer_missing_fact"
            elif judge_answers and not cited_correct:
                failure = "citation_miss"
        elif judge_answers:
            if item["expected_behavior"] == "decline_advice":
                failure = None if handled else "advice_not_declined"
            else:
                failure = None if handled else "answered_unanswerable"

        results.append(
            {
                "id": item["id"],
                "category": item["category"],
                "question": item["question"],
                "rank": rank,
                "hit": rank is not None if answerable else None,
                "rr": reciprocal_rank(rank) if answerable else None,
                "evidence_rank": ev_rank,
                "evidence_hit": ev_rank is not None if answerable else None,
                "evidence_rr": reciprocal_rank(ev_rank) if answerable else None,
                "cited_correct": cited_correct if judge_answers else None,
                "answer_correct": answer_correct,
                "terms_correct": terms_correct,
                "handled": handled,
                "failure": failure,
                "answer": answer.text,
                "citations": [{"file": c.file, "page": c.page} for c in answer.citations],
                "retrieved": [{"file": h.file, "page": h.page, "distance": round(h.distance, 4)} for h in answer.hits],
                "trace": getattr(answer, "trace", []),
                "latency": latency,
                "llm_calls": calls.n,
            }
        )
    return results


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def summarize(results: list[dict]) -> dict:
    answerable = [r for r in results if r["category"] in ANSWERABLE]
    others = [r for r in results if r["category"] not in ANSWERABLE]
    judged = [r for r in others if r["handled"] is not None]

    by_category = {}
    for category in sorted({r["category"] for r in answerable}):
        rows = [r for r in answerable if r["category"] == category]
        by_category[category] = {
            "n": len(rows),
            "hit_rate": _mean([1.0 if r["hit"] else 0.0 for r in rows]),
            "mrr": _mean([r["rr"] for r in rows]),
            "evidence_hit_rate": _mean([1.0 if r["evidence_hit"] else 0.0 for r in rows]),
            "evidence_mrr": _mean([r["evidence_rr"] for r in rows]),
        }

    cited = [r for r in answerable if r["cited_correct"] is not None]
    checked = [r for r in answerable if r["answer_correct"] is not None]
    termed = [r for r in answerable if r.get("terms_correct") is not None]
    return {
        "facts_checked": len(checked),
        "answer_correct": _mean([1.0 if r["answer_correct"] else 0.0 for r in checked]) if checked else None,
        "terms_checked": len(termed),
        "terms_correct": _mean([1.0 if r["terms_correct"] else 0.0 for r in termed]) if termed else None,
        "questions": len(results),
        "answerable": len(answerable),
        "hits": sum(1 for r in answerable if r["hit"]),
        "hit_rate": _mean([1.0 if r["hit"] else 0.0 for r in answerable]),
        "mrr": _mean([r["rr"] for r in answerable]),
        "evidence_hits": sum(1 for r in answerable if r["evidence_hit"]),
        "evidence_hit_rate": _mean([1.0 if r["evidence_hit"] else 0.0 for r in answerable]),
        "evidence_mrr": _mean([r["evidence_rr"] for r in answerable]),
        "cited_correct": _mean([1.0 if r["cited_correct"] else 0.0 for r in cited]) if cited else None,
        "not_answerable": len(others),
        "handled": sum(1 for r in judged if r["handled"]) if judged else None,
        "avg_latency": _mean([r["latency"] for r in results]),
        "avg_llm_calls": _mean([float(r["llm_calls"]) for r in results]),
        "by_category": by_category,
        "failures": dict(Counter(r["failure"] for r in results if r["failure"])),
    }
