from eval.both_eval import load_cases, score, summarize


def test_golden_cases_are_complete():
    cases = load_cases()
    assert len(cases) >= 7
    assert all({"id", "question", "sql_key", "docs_key"} <= set(c) for c in cases)


def test_score_looks_for_each_key_in_its_own_part():
    case = {"sql_key": "Client Maple", "docs_key": "1,000"}
    assert score(case, sql_text="Client Maple | 879,000.00", docs_text="RM1,000.00") == (True, True)
    assert score(case, sql_text="I cannot answer this", docs_text="RM1,000.00") == (False, True)
    # a key that only shows up in the other tool's text must not count
    assert score(case, sql_text="1,000", docs_text="Client Maple") == (False, False)


def test_summary_counts_each_part_and_both():
    records = [
        {"sql_ok": True, "docs_ok": True, "seconds": 2.0},
        {"sql_ok": True, "docs_ok": False, "seconds": 4.0},
        {"sql_ok": False, "docs_ok": False, "seconds": 6.0},
    ]
    s = summarize(records)
    assert (s["sql_part"], s["docs_part"], s["both_parts"]) == ("2/3", "1/3", "1/3")
    assert s["avg_seconds"] == 4.0
