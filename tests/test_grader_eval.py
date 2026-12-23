import json

import pytest

from app.rag.baseline import Hit
from app.rag.grader import CHUNK_CHARS
from eval.grader_eval import main, run_grader_eval, summarize_grader, truth_sufficient


def chunk(text, file="a.pdf", page=1):
    return Hit(text=text, file=file, page=page, distance=0.1)


def answerable(id_, phrase="fact one", page=1, **extra):
    return {
        "id": id_, "category": "factsheet", "question": f"q {id_}", "gold_answer": "g",
        "expected": [{"file": "a.pdf", "page": page}], "evidence": [phrase], **extra,
    }


UNANSWERABLE = {"id": "u1", "category": "unanswerable", "question": "q u1", "gold_answer": "n",
                "expected": [], "expected_behavior": "not_found"}
ADVICE = {"id": "d1", "category": "advice", "question": "q d1", "gold_answer": "n",
          "expected": [], "expected_behavior": "decline_advice"}


# ---------- ground truth ----------

def test_truth_is_true_only_when_a_chunk_of_the_expected_page_has_the_evidence():
    item = answerable("g1")
    assert truth_sufficient(item, [chunk("this has fact one in it")]) is True
    assert truth_sufficient(item, [chunk("nothing relevant")]) is False
    assert truth_sufficient(item, [chunk("fact one", page=2)]) is False  # wrong page


def test_truth_for_unanswerable_questions_is_always_false():
    assert truth_sufficient(UNANSWERABLE, [chunk("fact one")]) is False


# ---------- running + summarising ----------

def retriever(question, k):
    # q g1 -> chunk with the fact; q g2 -> chunk without it; everything else -> unrelated chunk
    if question == "q g1":
        return [chunk("fact one")]
    return [chunk("unrelated")]


def test_run_classifies_every_outcome_and_skips_advice_questions():
    items = [answerable("g1"), answerable("g2"), answerable("g3"), UNANSWERABLE, ADVICE]
    verdicts = {"q g1": True, "q g2": False, "q g3": True, "q u1": True}

    results = {r["id"]: r for r in run_grader_eval(items, retriever, lambda q, hits: verdicts[q])}
    assert set(results) == {"g1", "g2", "g3", "u1"}  # advice question is not graded
    assert results["g1"]["outcome"] == "correct_accept"   # fact present, grader says enough
    assert results["g2"]["outcome"] == "correct_reject"   # fact absent, grader says not enough
    assert results["g3"]["outcome"] == "accepted_bad"     # fact absent, grader says enough
    assert results["u1"]["outcome"] == "accepted_bad"     # unanswerable, grader says enough


def test_rejecting_a_good_search_is_its_own_outcome():
    results = run_grader_eval([answerable("g1")], retriever, lambda q, hits: False)
    assert results[0]["truth"] is True and results[0]["outcome"] == "rejected_good"


def test_summary_rates_use_the_right_denominators():
    items = [answerable("g1"), answerable("g2"), answerable("g3"), answerable("g4"), UNANSWERABLE]

    def r(question, k):
        return [chunk("fact one")] if question in ("q g1", "q g2") else [chunk("unrelated")]

    # g1 good->reject, g2 good->accept, g3 bad->accept, g4 bad->reject, u1 bad->reject
    verdicts = {"q g1": False, "q g2": True, "q g3": True, "q g4": False, "q u1": False}
    s = summarize_grader(run_grader_eval(items, r, lambda q, hits: verdicts[q]))
    assert s["n"] == 5 and s["good_searches"] == 2 and s["bad_searches"] == 3
    assert s["rejected_good"] == 1 and s["rejects_good_rate"] == pytest.approx(0.5)
    assert s["accepted_bad"] == 1 and s["accepts_bad_rate"] == pytest.approx(1 / 3)
    assert s["accuracy"] == pytest.approx(3 / 5)


def test_summary_handles_having_no_good_or_no_bad_searches():
    s = summarize_grader(run_grader_eval([UNANSWERABLE], retriever, lambda q, hits: False))
    assert s["good_searches"] == 0 and s["rejects_good_rate"] is None


# ---------- evidence hidden by the grader's cut ----------

def test_flags_evidence_that_lies_past_what_the_grader_sees():
    late = "x" * CHUNK_CHARS + " fact one"
    results = run_grader_eval([answerable("g1")], lambda q, k: [chunk(late)], lambda q, hits: False)
    assert results[0]["truth"] is True and results[0]["cut_off"] is True
    assert summarize_grader(results)["cut_off"] == 1


def test_evidence_inside_the_cut_is_not_flagged():
    results = run_grader_eval([answerable("g1")], retriever, lambda q, hits: True)
    assert results[0]["cut_off"] is False


# ---------- question sets and tags ----------

def test_tag_and_paraphrase_set_get_their_own_results_file(tmp_path):
    code = main(
        ["--set", "paraphrase", "--tag", "modelx", "--limit", "2"],
        retriever=lambda q, k: [chunk("unrelated")],
        grader=lambda q, hits: False,
        results_dir=tmp_path,
    )
    assert code == 0
    saved = json.loads((tmp_path / "grader-paraphrase-modelx.json").read_text(encoding="utf-8"))
    assert saved["set"] == "paraphrase" and saved["tag"] == "modelx" and saved["summary"]["n"] == 2
    assert all(r["id"].endswith("p") for r in saved["results"])


# ---------- CLI ----------

def test_main_prints_a_table_and_saves_json(tmp_path, capsys):
    items_path = tmp_path / "golden.jsonl"
    items_path.write_text("\n".join(json.dumps(i) for i in [answerable("g1"), UNANSWERABLE]), encoding="utf-8")

    code = main(
        ["--golden", str(items_path)],
        retriever=retriever,
        grader=lambda q, hits: True,
        results_dir=tmp_path / "out",
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "Rejects good searches" in out and "Accepts bad searches" in out
    saved = json.loads((tmp_path / "out" / "grader.json").read_text(encoding="utf-8"))
    assert saved["summary"]["n"] == 2 and len(saved["results"]) == 2
