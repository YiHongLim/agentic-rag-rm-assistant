import pytest

from eval.split_eval import load_cases, score, summarize

CASE = {"sql_word": "birch", "docs_word": "strategy"}
DOCS, SQL = "What is the strategy of the KAF Bond Fund?", "How much does Client Birch hold?"


def test_each_half_in_its_own_place_passes():
    assert score(CASE, DOCS, SQL)


def test_swapped_halves_and_an_unsplit_question_fail():
    assert not score(CASE, SQL, DOCS)
    whole = "What is the strategy, and how much does Client Birch hold?"
    assert not score(CASE, whole, whole)


def test_the_placeholder_is_required_only_for_chained_cases():
    linked = "What is the strategy of <RESULT>?"
    assert score({**CASE, "chained": True}, linked, SQL)
    assert not score({**CASE, "chained": True}, DOCS, SQL)
    assert not score(CASE, linked, SQL)


def test_summary_counts_each_order():
    records = [{"first": "docs", "ok": False}, {"first": "docs", "ok": True}, {"first": "sql", "ok": True}]
    assert summarize(records) == {"passed": "2/3", "docs_first": "1/2", "sql_first": "1/1"}


@pytest.mark.parametrize("name", ["split_golden", "split_holdout"])
def test_both_orders_are_covered(name):
    assert {c["first"] for c in load_cases(name)} == {"docs", "sql"}
