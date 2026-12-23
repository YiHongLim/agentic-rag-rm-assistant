"""How many passages the app reads. The KAF "within 7 days" passage ranks 6th or 7th for "how soon is a sale paid?"."""
import inspect

from app.rag import agentic, baseline, retrievers
from eval import grader_eval, metrics, run_eval


def test_the_app_reads_ten_passages():
    assert baseline.TOP_K == 10


def test_the_search_and_every_evaluation_use_the_same_number():
    for function in (baseline.retrieve, baseline.answer, agentic.answer, retrievers.hybrid_retrieve,
                     metrics.run_questions, grader_eval.run_grader_eval):
        assert inspect.signature(function).parameters["k"].default == baseline.TOP_K, function


def test_run_eval_uses_the_same_number_by_default(tmp_path):
    seen = []

    def system(question, k):
        seen.append(k)
        return baseline.Answer(text="x", citations=[], hits=[])

    run_eval.main(["--system", "fake", "--limit", "1"], systems={"fake": system}, results_dir=tmp_path)
    assert seen == [baseline.TOP_K]
