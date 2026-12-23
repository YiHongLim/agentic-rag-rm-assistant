import json

from eval.rescore import rescore, rescore_file

ITEMS = [
    {"id": "q1", "category": "factsheet", "question": "fee?", "expected": [], "gold_answer": "0.40%", "key_facts": ["0.40%"]},
    {"id": "q2", "category": "unanswerable", "question": "lock-in?", "expected": [], "gold_answer": "g", "expected_behavior": "not_found"},
    {"id": "q3", "category": "regulation", "question": "rule?", "expected": [], "gold_answer": "reviewed annually",
     "key_terms": [["annually"]]},
]


def saved(rows):
    return {"system": "agentic", "mode": "full", "results": rows}


def row(id, answer, citations=(), **old):
    base = {"id": id, "answer": answer, "citations": list(citations), "answer_correct": None, "handled": None}
    base.update(old)
    return base


def test_rescore_finds_a_changed_verdict_and_leaves_the_rest():
    result = rescore(
        saved([
            row("q1", "The fee is 0.4% a year", answer_correct=False),
            row("q2", "I could not find this.", handled=True),
        ]),
        ITEMS,
    )
    assert [(c["id"], c["field"], c["old"], c["new"]) for c in result["changes"]] == [("q1", "answer_correct", False, True)]
    assert result["new"]["facts_correct"] == 1 and result["old"]["facts_correct"] == 0


def test_rescore_scores_key_terms_even_when_the_file_never_had_them():
    result = rescore(saved([row("q3", "Reviewed annually [1]", [{"file": "a", "page": 1}])]), ITEMS)
    assert result["new"]["terms_correct"] == 1 and result["new"]["terms_checked"] == 1


def test_rescore_skips_rows_with_no_saved_answer_and_unknown_ids():
    result = rescore(saved([row("q1", ""), row("zz", "something")]), ITEMS)
    assert result["changes"] == [] and result["new"]["facts_checked"] == 0


def test_rescore_file_reads_a_results_file_and_never_writes_it(tmp_path):
    path = tmp_path / "agentic-test.json"
    path.write_text(json.dumps(saved([row("q1", "0.4%", answer_correct=False)])), encoding="utf-8")
    before = path.read_text(encoding="utf-8")
    result = rescore_file(path, ITEMS)
    assert result["changes"][0]["id"] == "q1"
    assert path.read_text(encoding="utf-8") == before
