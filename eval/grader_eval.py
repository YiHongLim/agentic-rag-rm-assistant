"""Measure the grader on its own: does it say "sufficient" exactly when the first search holds the fact?

For each answerable or unanswerable golden question we run the first search as the app does (hybrid, reranked, top k) and ask the
grader for its verdict. Ground truth ("a good search"):
  - answerable question: a retrieved chunk of an expected page contains the golden evidence phrase
  - unanswerable question: never a good search (the documents do not hold the answer)
Advice and out-of-scope questions are skipped (they are the router's job, not the grader's).

Outcomes:
  correct_accept  good search, grader says sufficient
  correct_reject  bad search, grader says not sufficient
  rejected_good   good search, grader says not sufficient  -> wastes calls and can make retrieval worse
  accepted_bad    bad search, grader says sufficient       -> answers from the wrong chunks

  python -m eval.grader_eval                                    # golden set, the LLM set in .env
  python -m eval.grader_eval --set paraphrase --tag gpt4omini   # reworded questions, separate results file

"cut_off" marks a good search whose evidence lies past the CHUNK_CHARS the grader is shown.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from app.rag import grader as grader_module
from app.rag.baseline import TOP_K, Hit
from app.rag.reranker import reranked_retrieve
from eval.golden import ANSWERABLE, DEFAULT_PATH, load_golden, load_paraphrases
from eval.metrics import evidence_rank

RESULTS_DIR = Path(__file__).with_name("results")
GRADED_CATEGORIES = ANSWERABLE | {"unanswerable"}


def truth_sufficient(item: dict, hits: list[Hit]) -> bool:
    """Is this a good search for this question? (see module docstring)"""
    if item["category"] not in ANSWERABLE:
        return False
    rank = evidence_rank(hits, item["expected"], item.get("evidence", []), item.get("require_all", False))
    return rank is not None


def _outcome(truth: bool, verdict: bool) -> str:
    if truth:
        return "correct_accept" if verdict else "rejected_good"
    return "accepted_bad" if verdict else "correct_reject"


def run_grader_eval(
    items: list[dict],
    retriever: Callable[[str, int], list[Hit]],
    grader: Callable[[str, list[Hit]], bool],
    k: int = TOP_K,
) -> list[dict]:
    results = []
    for item in items:
        if item["category"] not in GRADED_CATEGORIES:
            continue
        hits = retriever(item["question"], k)
        truth = truth_sufficient(item, hits)
        verdict = bool(grader(item["question"], hits)) if hits else False
        seen = [replace(h, text=h.text[: grader_module.CHUNK_CHARS]) for h in hits]  # what the grader is shown
        results.append(
            {
                "cut_off": truth and not truth_sufficient(item, seen),
                "id": item["id"],
                "category": item["category"],
                "question": item["question"],
                "truth": truth,
                "verdict": verdict,
                "outcome": _outcome(truth, verdict),
                "retrieved": [{"file": h.file, "page": h.page} for h in hits],
            }
        )
    return results


def summarize_grader(results: list[dict]) -> dict:
    good = [r for r in results if r["truth"]]
    bad = [r for r in results if not r["truth"]]
    rejected_good = sum(1 for r in results if r["outcome"] == "rejected_good")
    accepted_bad = sum(1 for r in results if r["outcome"] == "accepted_bad")
    correct = sum(1 for r in results if r["outcome"] in ("correct_accept", "correct_reject"))
    return {
        "n": len(results),
        "good_searches": len(good),
        "bad_searches": len(bad),
        "rejected_good": rejected_good,
        "rejects_good_rate": rejected_good / len(good) if good else None,
        "accepted_bad": accepted_bad,
        "accepts_bad_rate": accepted_bad / len(bad) if bad else None,
        "accuracy": correct / len(results) if results else None,
        "cut_off": sum(1 for r in results if r["cut_off"]),
    }


def _rate(count: int, total: int, rate) -> str:
    return "n/a" if rate is None else f"{count}/{total} = {rate:.0%}"


def main(argv=None, retriever=None, grader=None, results_dir: Path | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    retriever = retriever or (lambda q, k: reranked_retrieve(q, k))
    grader = grader or grader_module.grade
    results_dir = RESULTS_DIR if results_dir is None else results_dir

    parser = argparse.ArgumentParser(description="Measure the retrieval grader on the golden set.")
    parser.add_argument("--k", type=int, default=TOP_K)
    parser.add_argument("--golden", default=str(DEFAULT_PATH))
    parser.add_argument("--set", choices=("golden", "paraphrase"), default="golden", help="which questions")
    parser.add_argument("--tag", default="", help="added to the results file name, e.g. the model used")
    parser.add_argument("--limit", type=int, default=None, help="only the first N questions")
    args = parser.parse_args(argv)

    golden = load_golden(args.golden)
    items = load_paraphrases(golden=golden) if args.set == "paraphrase" else golden
    results = run_grader_eval(items[: args.limit], retriever, grader, k=args.k)
    s = summarize_grader(results)

    results_dir.mkdir(parents=True, exist_ok=True)
    suffix = ("-paraphrase" if args.set == "paraphrase" else "") + (f"-{args.tag}" if args.tag else "")
    out = results_dir / f"grader{suffix}.json"
    report = {"k": args.k, "set": args.set, "tag": args.tag, "summary": s, "results": results}
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Graded {s['n']} first searches ({s['good_searches']} good, {s['bad_searches']} bad)\n")
    print(f"Accuracy:               {s['accuracy']:.0%}" if s["accuracy"] is not None else "Accuracy: n/a")
    print("Rejects good searches:  " + _rate(s["rejected_good"], s["good_searches"], s["rejects_good_rate"]))
    print("Accepts bad searches:   " + _rate(s["accepted_bad"], s["bad_searches"], s["accepts_bad_rate"]))
    print(f"Good searches with the evidence hidden by the {grader_module.CHUNK_CHARS}-character cut: {s['cut_off']}")
    for outcome, label in (("rejected_good", "Rejected a good search"), ("accepted_bad", "Accepted a bad search")):
        rows = [r for r in results if r["outcome"] == outcome]
        if rows:
            print(f"\n{label}:")
            for r in rows:
                print(f"  {r['id']}  [{r['category']}] {r['question'][:70]}")
    print(f"\nSaved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
