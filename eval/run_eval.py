"""Run the golden set through a system and print the results-table row.

  python -m eval.run_eval --system baseline                 # full run: retrieval + answers (calls the LLM)
  python -m eval.run_eval --system baseline --retrieval-only  # hit rate / MRR only, no LLM, fast
  python -m eval.run_eval --system baseline --limit 5         # quick smoke run
  python -m eval.run_eval --system agentic --set paraphrase   # the answerable questions, reworded
  python -m eval.run_eval --system agentic --tag gpt4omini    # keep results apart when the model changes

Per-question details and the summary are saved to eval/results/<system>[-retrieval].json.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path

from app.rag import agentic, baseline
from app.rag.baseline import TOP_K, Answer, retrieve
from app.rag.reranker import reranked_retrieve
from app.rag.retrievers import hybrid_retrieve
from eval.golden import load_golden, load_paraphrases
from eval.metrics import run_questions, summarize

RESULTS_DIR = Path(__file__).with_name("results")

SYSTEMS: dict[str, Callable] = {
    "baseline": lambda question, k: baseline.answer(question, k=k),
    "hybrid": lambda question, k: baseline.answer(question, k=k, retriever=hybrid_retrieve),
    "rerank": lambda question, k: baseline.answer(question, k=k, retriever=reranked_retrieve),
    "agentic": lambda question, k: agentic.answer(question, k=k),
    "agentic-strict": lambda question, k: agentic.answer(question, k=k, refuse_if_insufficient=True),
}
# Which retriever a system uses, for --retrieval-only runs (default: vector search).
RETRIEVERS: dict[str, Callable] = {
    "hybrid": hybrid_retrieve,
    "rerank": hybrid_retrieve,  # these runs use no LLM, so no reranking either
    "agentic": hybrid_retrieve,
    "agentic-strict": hybrid_retrieve,
}
LABELS = {
    "baseline": "Baseline RAG",
    "hybrid": "Baseline + hybrid retrieval",
    "rerank": "Baseline + hybrid + reranker (no loop)",
    "agentic": "Agentic (hybrid + rerank + grade + rewrite)",
    "agentic-strict": "Agentic, refuse if ungraded",
    "agentic-hybrid": "Agentic + hybrid/reranker",
}

TABLE_HEADER = (
    "| System | Hit rate | MRR | Unanswerable handled | Avg latency | LLM calls |\n"
    "|---|---|---|---|---|---|"
)


def format_row(label: str, s: dict) -> str:
    handled = "n/a" if s["handled"] is None else f"{s['handled']}/{s['not_answerable']}"
    return (
        f"| {label} | {s['hit_rate']:.2f} | {s['mrr']:.2f} | {handled} | "
        f"{s['avg_latency']:.1f}s | {s['avg_llm_calls']:.1f} |"
    )


def _retrieval_only(system_name: str) -> Callable:
    retriever = RETRIEVERS.get(system_name, retrieve)
    return lambda question, k: Answer(text="", citations=[], hits=retriever(question, k))


def main(argv: list[str] | None = None, systems: dict | None = None, results_dir: Path | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    systems = SYSTEMS if systems is None else systems
    results_dir = RESULTS_DIR if results_dir is None else results_dir

    parser = argparse.ArgumentParser(description="Evaluate a RAG system on the golden set.")
    parser.add_argument("--system", default="baseline")
    parser.add_argument("--k", type=int, default=TOP_K)
    parser.add_argument("--retrieval-only", action="store_true", help="skip the LLM; hit rate and MRR only")
    parser.add_argument("--limit", type=int, default=None, help="only the first N questions")
    parser.add_argument("--set", choices=("golden", "paraphrase"), default="golden",
                        help="paraphrase = the answerable questions reworded (eval/paraphrases.jsonl)")
    parser.add_argument("--tag", default="", help="added to the results file name, e.g. the model used, so runs are kept apart")
    args = parser.parse_args(argv)

    if args.system not in systems:
        print(f"Unknown system '{args.system}'. Choose from: {', '.join(systems)}", file=sys.stderr)
        return 2

    items = load_paraphrases() if args.set == "paraphrase" else load_golden()
    if args.limit:
        items = items[: args.limit]

    system = _retrieval_only(args.system) if args.retrieval_only else systems[args.system]
    results = run_questions(items, system, k=args.k, judge_answers=not args.retrieval_only)
    summary = summarize(results)

    label = LABELS.get(args.system, args.system) + (" (retrieval only)" if args.retrieval_only else "")
    suffix = ("-paraphrase" if args.set == "paraphrase" else "") + ("-retrieval" if args.retrieval_only else "") + (f"-{args.tag}" if args.tag else "")
    results_dir.mkdir(parents=True, exist_ok=True)
    out = results_dir / f"{args.system}{suffix}.json"
    out.write_text(
        json.dumps(
            {"system": args.system, "k": args.k, "mode": "retrieval-only" if args.retrieval_only else "full", "tag": args.tag,
             "summary": summary, "results": results},
            indent=2, ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(TABLE_HEADER)
    print(format_row(label, summary))
    print(f"\nAnswerable: {summary['hits']}/{summary['answerable']} retrieved in top {args.k}", end="")
    if summary["cited_correct"] is not None:
        print(f" | cited the right page: {summary['cited_correct']:.0%}", end="")
    if summary.get("answer_correct") is not None:
        n = summary["facts_checked"]
        print(f"\nAnswer contains the key fact: {round(summary['answer_correct'] * n)}/{n} numeric questions", end="")
    print(
        f"\nEvidence hit (right page AND chunk contains the fact): "
        f"{summary['evidence_hits']}/{summary['answerable']} = {summary['evidence_hit_rate']:.2f}"
        f" | evidence MRR {summary['evidence_mrr']:.2f}"
    )
    print("\nBy category (page hit / page MRR | evidence hit / evidence MRR):")
    for category, row in summary["by_category"].items():
        print(
            f"  {category:<12} n={row['n']:<3} {row['hit_rate']:.2f} / {row['mrr']:.2f}"
            f" | {row['evidence_hit_rate']:.2f} / {row['evidence_mrr']:.2f}"
        )
    if summary["failures"]:
        print("\nFailure taxonomy:", ", ".join(f"{k}={v}" for k, v in sorted(summary["failures"].items())))
        for r in results:
            if r["failure"]:
                print(f"  {r['id']}  {r['failure']:<22} {r['question'][:70]}")
    print(f"\nSaved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
