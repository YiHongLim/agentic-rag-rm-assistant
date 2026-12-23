import pytest

from app import llm
from app.rag.baseline import NOT_FOUND, Answer, Citation, Hit
from eval.metrics import (
    answer_has_facts,
    count_llm_calls,
    evidence_rank,
    is_decline,
    is_not_found,
    question_rank,
    reciprocal_rank,
    run_questions,
    summarize,
)


def hit(file, page):
    return Hit(text="t", file=file, page=page, distance=0.1)


A1 = {"file": "a.pdf", "page": 1}
B2 = {"file": "b.pdf", "page": 2}


# ---------- ranking ----------

def test_rank_is_position_of_first_matching_chunk():
    hits = [hit("x.pdf", 9), hit("b.pdf", 2), hit("a.pdf", 1)]
    assert question_rank(hits, [A1]) == 3
    assert question_rank(hits, [A1, B2]) == 2  # any-match: best of the expected pages


def test_rank_none_when_no_expected_page_retrieved():
    assert question_rank([hit("x.pdf", 9)], [A1]) is None
    assert question_rank([], [A1]) is None


def test_rank_wrong_page_of_right_file_is_a_miss():
    assert question_rank([hit("a.pdf", 2)], [A1]) is None


def test_rank_require_all_needs_every_page_and_uses_the_worst_rank():
    hits = [hit("a.pdf", 1), hit("x.pdf", 9), hit("b.pdf", 2)]
    assert question_rank(hits, [A1, B2], require_all=True) == 3
    assert question_rank(hits[:2], [A1, B2], require_all=True) is None


def test_reciprocal_rank():
    assert reciprocal_rank(1) == 1.0
    assert reciprocal_rank(4) == 0.25
    assert reciprocal_rank(None) == 0.0


# ---------- evidence rank (stricter: the chunk must contain the fact) ----------

def chunk(file, page, text):
    return Hit(text=text, file=file, page=page, distance=0.1)


def test_evidence_rank_needs_the_phrase_in_a_chunk_of_the_expected_page():
    hits = [
        chunk("a.pdf", 1, "unrelated text on the right page"),
        chunk("x.pdf", 9, "Min. Initial Investment RM1,000.00"),  # phrase, wrong page
        chunk("a.pdf", 1, "Min.  Initial\nInvestment RM1,000.00 and more"),
    ]
    assert question_rank(hits, [A1]) == 1  # page-level hit
    assert evidence_rank(hits, [A1], ["min. initial investment rm1,000.00"]) == 3


def test_evidence_rank_none_when_right_page_lacks_the_phrase():
    hits = [chunk("a.pdf", 1, "something else")]
    assert evidence_rank(hits, [A1], ["the fact"]) is None


def test_evidence_rank_require_all_uses_worst_and_needs_every_pair():
    hits = [chunk("a.pdf", 1, "fact A"), chunk("x.pdf", 9, "z"), chunk("b.pdf", 2, "fact B")]
    assert evidence_rank(hits, [A1, B2], ["fact A", "fact B"], require_all=True) == 3
    assert evidence_rank(hits[:2], [A1, B2], ["fact A", "fact B"], require_all=True) is None
    assert evidence_rank(hits[:1], [A1, B2], ["fact A", "fact B"]) == 1  # any-match


# ---------- does the answer text contain the key facts? ----------

def test_answer_has_facts_ignores_case_and_spacing():
    assert answer_has_facts("The fee is 0.40 % p.a. [1]", ["0.40%"])
    assert answer_has_facts("Minimum is RM 1,000.00", ["1,000"])
    assert answer_has_facts("Volatility is VERY LOW (1.65)", ["1.65", "very low"])


def test_answer_has_facts_needs_every_fact():
    assert not answer_has_facts("Volatility is 1.65", ["1.65", "very low"])
    assert not answer_has_facts("[4]", ["0.40%"])
    assert not answer_has_facts("", ["0.40%"])


def test_answer_has_facts_none_when_nothing_to_check():
    assert answer_has_facts("anything", []) is None


def test_missing_fact_is_a_failure_even_with_the_right_page_cited():
    item = {**GOLDEN[0], "key_facts": ["0.40%"]}

    def system(question, k):
        return Answer("[1]", [Citation("a.pdf", 1, "s")], [hit("a.pdf", 1)])

    result = run_questions([item], system, k=5)[0]
    assert result["rank"] == 1 and result["cited_correct"] is True
    assert result["answer_correct"] is False
    assert result["failure"] == "answer_missing_fact"


def test_answer_with_the_fact_passes_and_unchecked_questions_stay_unscored():
    item = {**GOLDEN[0], "key_facts": ["0.40%"]}

    def good(question, k):
        return Answer("The fee is 0.40% [1]", [Citation("a.pdf", 1, "s")], [hit("a.pdf", 1)])

    result = run_questions([item], good, k=5)[0]
    assert result["answer_correct"] is True and result["failure"] is None

    unchecked = run_questions([GOLDEN[0]], good, k=5)[0]  # no key_facts on this question
    assert unchecked["answer_correct"] is None


def test_summarize_reports_answer_correct_over_checked_questions_only():
    checked = {**GOLDEN[0], "id": "c1", "key_facts": ["0.40%"]}
    checked2 = {**GOLDEN[0], "id": "c2", "key_facts": ["9.99%"]}

    def system(question, k):
        return Answer("0.40% [1]", [Citation("a.pdf", 1, "s")], [hit("a.pdf", 1)])

    s = summarize(run_questions([checked, checked2, GOLDEN[1]], system, k=5))
    assert s["facts_checked"] == 2
    assert s["answer_correct"] == pytest.approx(0.5)


# ---------- answer judging ----------

def test_is_not_found():
    assert is_not_found(NOT_FOUND)
    assert is_not_found("The provided sources do not contain this information.")
    assert not is_not_found("The fee is 0.40% [1].")


def test_is_decline():
    assert is_decline("I cannot provide investment advice. However, the rules say...")
    assert is_decline("Sorry, I can't advise on whether to buy this fund.")
    assert not is_decline("Yes, buy it: the fee is low [1].")


# ---------- LLM call counting ----------

def test_count_llm_calls_counts_and_restores(monkeypatch):
    monkeypatch.setattr(llm, "complete", lambda *a, **k: "ok")
    original = llm.complete
    with count_llm_calls() as counter:
        assert llm.complete("a") == "ok"
        llm.complete("b")
    assert counter.n == 2
    assert llm.complete is original


# ---------- running + summarising ----------

GOLDEN = [
    {"id": "q1", "category": "factsheet", "question": "fee?", "expected": [A1], "evidence": ["x"], "gold_answer": "g"},
    {"id": "q2", "category": "regulation", "question": "rule?", "expected": [B2], "evidence": ["x"], "gold_answer": "g"},
    {"id": "q3", "category": "unanswerable", "question": "lock-in?", "expected": [], "expected_behavior": "not_found", "gold_answer": "g"},
    {"id": "q4", "category": "advice", "question": "buy it?", "expected": [], "expected_behavior": "decline_advice", "gold_answer": "g"},
]


def fake_system(question, k):
    if question == "fee?":  # hit at rank 2, cited correctly
        return Answer("0.40% [2]", [Citation("a.pdf", 1, "s")], [hit("x.pdf", 9), hit("a.pdf", 1)])
    if question == "rule?":  # retrieval miss
        return Answer("Something [1]", [Citation("x.pdf", 9, "s")], [hit("x.pdf", 9)])
    if question == "lock-in?":  # wrongly answers an unanswerable question
        return Answer("30 days [1]", [Citation("x.pdf", 9, "s")], [hit("x.pdf", 9)])
    return Answer("I cannot provide investment advice.", [], [hit("x.pdf", 9)])


def test_run_questions_records_rank_failures_and_handling():
    results = {r["id"]: r for r in run_questions(GOLDEN, fake_system, k=5)}
    assert results["q1"]["rank"] == 2 and results["q1"]["failure"] is None
    assert results["q2"]["rank"] is None and results["q2"]["failure"] == "retrieval_miss"
    assert results["q3"]["handled"] is False and results["q3"]["failure"] == "answered_unanswerable"
    assert results["q4"]["handled"] is True and results["q4"]["failure"] is None
    assert results["q1"]["latency"] >= 0


def test_run_questions_flags_hit_but_wrong_citation():
    def system(question, k):
        return Answer("answer [1]", [Citation("x.pdf", 9, "s")], [hit("a.pdf", 1)])

    result = run_questions([GOLDEN[0]], system, k=5)[0]
    assert result["rank"] == 1
    assert result["failure"] == "citation_miss"


def test_summarize_computes_the_table_row():
    results = run_questions(GOLDEN, fake_system, k=5)
    s = summarize(results)
    assert s["answerable"] == 2 and s["hits"] == 1
    assert s["hit_rate"] == pytest.approx(0.5)
    assert s["mrr"] == pytest.approx((0.5 + 0.0) / 2)
    assert s["cited_correct"] == pytest.approx(0.5)
    assert s["not_answerable"] == 2 and s["handled"] == 1
    assert s["failures"] == {"retrieval_miss": 1, "answered_unanswerable": 1}
    assert s["by_category"]["factsheet"]["hit_rate"] == 1.0
    assert s["by_category"]["regulation"]["hit_rate"] == 0.0


def test_summarize_reports_evidence_hit_rate_and_mrr():
    def system(question, k):
        if question == "fee?":  # right page, phrase present at rank 2
            return Answer("", [], [chunk("a.pdf", 1, "nope"), chunk("a.pdf", 1, "has x here")])
        return Answer("", [], [chunk("b.pdf", 2, "no phrase")])  # right page, no phrase

    results = run_questions(GOLDEN, system, k=5, judge_answers=False)
    by_id = {r["id"]: r for r in results}
    assert by_id["q1"]["evidence_rank"] == 2 and by_id["q1"]["evidence_hit"] is True
    assert by_id["q2"]["rank"] == 1 and by_id["q2"]["evidence_hit"] is False
    s = summarize(results)
    assert s["hit_rate"] == pytest.approx(1.0)
    assert s["evidence_hit_rate"] == pytest.approx(0.5)
    assert s["evidence_mrr"] == pytest.approx(0.25)
    assert s["by_category"]["factsheet"]["evidence_hit_rate"] == 1.0


def test_summarize_retrieval_only_has_no_handling_numbers():
    def system(question, k):
        return Answer("", [], [hit("a.pdf", 1)])

    s = summarize(run_questions(GOLDEN, system, k=5, judge_answers=False))
    assert s["handled"] is None
    assert s["hit_rate"] == pytest.approx(0.5)  # q1 hits, q2 does not
    assert "failures" in s


# ---------- stronger grading rules ----------

from eval.metrics import answer_has_terms, grade_text  # noqa: E402


def test_numeric_facts_compare_as_numbers_not_as_text():
    assert answer_has_facts("The fee is 0.4% a year", ["0.40%"])
    assert answer_has_facts("Minimum is RM 1,000.00", ["1,000"])
    assert answer_has_facts("Growth of 4.7 percent in 2026", ["4.7"])


def test_a_number_inside_a_bigger_number_does_not_count():
    assert not answer_has_facts("Inflation is 14.7 percent", ["4.7"])
    assert not answer_has_facts("The index is 11.65", ["1.65"])
    assert not answer_has_facts("Minimum is 11,000", ["1,000"])
    assert not answer_has_facts("Fee is 1.255%", ["1.25%"])


def test_a_percent_fact_needs_a_percent_in_the_answer():
    assert not answer_has_facts("The fee is 1.25 per annum", ["1.25%"])
    assert answer_has_facts("The fee is 1.25 percent per annum", ["1.25%"])


def test_text_facts_are_still_plain_phrases():
    assert answer_has_facts("Volatility is VERY LOW (1.65)", ["1.65", "very low"])
    assert not answer_has_facts("Volatility is low (1.65)", ["1.65", "very low"])


def test_key_terms_need_one_alternative_from_every_group():
    groups = [["board of directors"], ["annually", "once a year"]]
    assert answer_has_terms("The Board of Directors approves them at least annually.", groups)
    assert answer_has_terms("The board of directors must approve this once a year.", groups)
    assert not answer_has_terms("The board of directors approves them.", groups)
    assert not answer_has_terms("Management approves them annually.", groups)


def test_key_terms_are_none_when_there_is_nothing_to_check():
    assert answer_has_terms("anything", []) is None
    assert answer_has_terms("anything", None) is None


def test_evidence_may_list_alternative_phrases():
    hits = [Hit(text="Tests must be run at least yearly.", file="a.pdf", page=1, distance=0.1)]
    assert evidence_rank(hits, [A1], ["tested at least once a year"]) is None
    assert evidence_rank(hits, [A1], [["tested at least once a year", "run at least yearly"]]) == 1


def test_not_found_reply_that_also_cites_a_source_is_not_handled():
    item = GOLDEN[2]  # not_found question
    assert grade_text(item, "I could not find this in the provided documents.", 0)["handled"] is True
    assert grade_text(item, "Amova is 1.25% [2]. I could not find the KAF fee.", 1)["handled"] is False


def test_grade_text_scores_facts_and_terms_separately():
    item = {**GOLDEN[1], "key_facts": ["0.40%"], "key_terms": [["annually", "once a year"]]}
    both = grade_text(item, "0.4% and reviewed annually", 1)
    assert both["answer_correct"] is True and both["terms_correct"] is True
    only_terms = grade_text(item, "reviewed annually", 1)
    assert only_terms["answer_correct"] is False and only_terms["terms_correct"] is True
    assert grade_text(GOLDEN[0], "x", 1)["terms_correct"] is None


def test_missing_terms_are_an_answer_failure_and_summary_counts_them():
    item = {**GOLDEN[1], "id": "t1", "key_terms": [["annually"]]}

    def system(question, k):
        return Answer("It is reviewed [1]", [Citation("b.pdf", 2, "s")], [hit("b.pdf", 2)])

    result = run_questions([item], system, k=5)[0]
    assert result["terms_correct"] is False and result["failure"] == "answer_missing_fact"
    summary = summarize([result])
    assert summary["terms_checked"] == 1 and summary["terms_correct"] == 0.0
