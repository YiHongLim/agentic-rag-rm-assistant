import json

import pytest

from app.rag.baseline import Hit
from eval.grounding_eval import (
    JUDGE_CASES,
    JUDGE_HOLDOUT,
    check_answer,
    check_judge,
    load_judge_cases,
    main,
    missing_numbers,
    quote_in_sources,
    saved_sources,
    score_judge,
    summarize_grounding,
)

KAF = Hit(text="KAF Bond Fund. Annual management fee 0.40% per annum\nof NAV. Paid within 7 days.", file="kaf.pdf", page=1, distance=0.1)


def reply(*claims):
    return json.dumps({"claims": [{"claim": c, "supported": s, "quotes": q, "reason": "r"} for c, s, q in claims]})


def judge(text):
    return lambda question, answer, hits: text


# ---------- the parts done by code ----------

def test_a_quote_must_really_be_in_a_source():
    assert quote_in_sources("annual management fee 0.40% per annum of NAV", [KAF])  # case and line breaks ignored
    assert quote_in_sources("KAF Bond Fund ... Paid within 7 days", [KAF])  # a shortened quote: every piece is there
    assert not quote_in_sources("payment is guaranteed", [KAF])
    assert not quote_in_sources("", [KAF])


def test_numbers_that_no_source_contains_are_listed():
    assert missing_numbers("The fee is 0.4% [1], paid within 7 days [2].", [KAF]) == []  # [1] is not a number claim
    assert missing_numbers("The fee is 0.45% [1].", [KAF]) == ["0.45%"]


def test_a_quote_may_skip_clutter_in_the_pdf_text_but_not_change_a_number():
    messy = [Hit(text="Annual Management Fee: TOP HOLDINGS* Up to 1.80% of the Fund’s NAV per annum", file="e.pdf", page=1, distance=0)]
    assert quote_in_sources("Annual Management Fee: Up to 1.80% of the Fund's NAV per annum", messy)
    assert not quote_in_sources("Annual Management Fee: Up to 1.90% of the Fund's NAV per annum", messy)


def test_a_sentence_about_one_fund_must_get_its_numbers_from_that_funds_file():
    kaf = Hit(text="Annual management fee 0.40%", file="factsheetMYKAFBF.pdf", page=1, distance=0)
    other = Hit(text="Annual Management Fee Up to 1.80%", file="factsheetMYESGDF.pdf", page=1, distance=0)  # no fund name
    assert missing_numbers("The KAF Bond Fund charges 1.80% [2].", [kaf, other]) == ["1.80%"]
    assert missing_numbers("The Eastspring fund charges 1.80% [2].", [kaf, other]) == []
    assert missing_numbers("KAF Bond charges 0.40% and Eastspring 1.80%.", [kaf, other]) == []


# ---------- one answer ----------

def test_a_remark_that_something_is_not_in_the_sources_is_not_a_claim():
    r = check_answer("q", "The fee is 0.40% [1]. Returns are not given in the sources.", [KAF], judge(reply(
        ("fee is 0.40%", True, ["fee 0.40% per annum"]), ("Returns are not given in the sources", True, []))))
    assert r["outcome"] == "grounded"


def test_supported_claims_with_real_quotes_are_grounded():
    r = check_answer("q", "The fee is 0.40% [1].", [KAF], judge(reply(("fee is 0.40%", True, ["fee 0.40% per annum"]))))
    assert r["outcome"] == "grounded"


def test_an_unsupported_claim_makes_the_answer_ungrounded():
    r = check_answer("q", "The fee is 0.40% [1]. It is the cheapest.", [KAF], judge(reply(
        ("fee is 0.40%", True, ["fee 0.40% per annum"]), ("it is the cheapest", False, []))))
    assert r["outcome"] == "ungrounded" and r["problems"][0]["claim"] == "it is the cheapest"


@pytest.mark.parametrize("quotes", [["the fee is guaranteed"], []])
def test_a_claim_with_an_invented_or_missing_quote_is_unconfirmed_not_grounded(quotes):
    r = check_answer("q", "The fee is guaranteed [1].", [KAF], judge(reply(("fee is guaranteed", True, quotes))))
    assert r["outcome"] == "unconfirmed" and "quote" in r["problems"][0]["reason"]


def test_a_wrong_number_is_caught_even_if_the_judge_misses_it():
    r = check_answer("q", "The fee is 0.45% [1].", [KAF], judge(reply(("fee is 0.45%", True, ["fee 0.40% per annum"]))))
    assert r["outcome"] == "ungrounded" and "0.45%" in r["problems"][0]["reason"]


def test_a_comparison_of_two_funds_needs_no_quote_of_its_own_but_must_still_be_supported():
    hits = [Hit(text="fee 0.40%", file="factsheetMYKAFBF.pdf", page=1, distance=0),
            Hit(text="fee 1.25%", file="factsheetMYNAMSDEM.pdf", page=1, distance=0)]
    text = "KAF charges 0.40% [1] and Amova 1.25% [2], so Amova is higher."
    assert check_answer("q", text, hits, judge(reply(("Amova is higher", True, []))))["outcome"] == "grounded"
    assert check_answer("q", text, hits, judge(reply(("KAF is higher", False, []))))["outcome"] == "ungrounded"


def test_a_not_found_reply_is_skipped_without_calling_the_judge():
    def never(*args):
        raise AssertionError("judge called")
    assert check_answer("q", "I could not find this in the provided documents.", [KAF], never)["outcome"] == "nothing_to_check"


@pytest.mark.parametrize("raw", ["no json here", "{}", '{"claims": []}', '{"claims": [{"claim": "x"}]}'])
def test_an_unreadable_verdict_is_never_counted_as_grounded(raw):
    assert check_answer("q", "The fee is 0.40% [1].", [KAF], judge(raw))["outcome"] == "judge_failed"


def test_summary_leaves_out_what_was_not_judged():
    rows = [{"outcome": o} for o in ("grounded", "grounded", "ungrounded", "unconfirmed", "nothing_to_check", "judge_failed", "sources_changed")]
    s = summarize_grounding(rows)
    assert (s["grounded"], s["judged"], s["unconfirmed"], s["nothing_to_check"], s["judge_failed"], s["sources_changed"]) == (2, 4, 1, 1, 1, 1)


# ---------- finding the sources of a saved answer ----------

def test_sources_come_from_the_last_search_and_must_match_the_saved_pages():
    row = {"question": "q", "retrieved": [{"file": "kaf.pdf", "page": 1}],
           "trace": [{"step": "retrieve", "query": "first"}, {"step": "retrieve", "query": "second"}, {"step": "answer"}]}
    asked = []

    def search(query, k):
        asked.append(query)
        return [KAF]

    assert saved_sources(row, 1, search) == [KAF] and asked == ["second"]
    row["retrieved"][0]["page"] = 9  # the index changed since the run: judging against other text would be unfair
    assert saved_sources(row, 1, search) is None


# ---------- testing the judge itself ----------

@pytest.mark.parametrize("path", [JUDGE_CASES, JUDGE_HOLDOUT])
def test_judge_cases_are_balanced_and_well_formed(path):
    cases = load_judge_cases(path)
    assert len({c["id"] for c in cases}) == len(cases) >= 12
    assert sum(c["grounded"] for c in cases) == len(cases) / 2
    assert all(c["question"] and c["answer"] and c["sources"] for c in cases)


def test_a_judge_case_can_use_the_text_of_a_real_page():
    case = {"id": "x", "kind": "k", "grounded": True, "question": "q", "answer": "The fee is 0.40% [1].",
            "sources": [{"file": "kaf.pdf", "page": 1}]}
    rows = check_judge([case], judge(reply(("fee", True, ["fee 0.40%"]))), chunks=lambda file, page: ["fee 0.40%"])
    assert rows[0]["outcome"] == "grounded"


def test_score_judge_counts_both_kinds_of_mistake():
    rows = [
        {"id": "a", "expected": True, "outcome": "grounded"}, {"id": "b", "expected": True, "outcome": "ungrounded"},
        {"id": "c", "expected": False, "outcome": "ungrounded"}, {"id": "d", "expected": False, "outcome": "grounded"},
        {"id": "e", "expected": False, "outcome": "judge_failed"},
    ]
    s = score_judge(rows)
    assert (s["good_passed"], s["good"], s["bad_caught"], s["bad"]) == (1, 2, 1, 3)
    assert s["mistakes"] == ["b", "d", "e"]


def test_main_saves_a_report_for_a_results_file(tmp_path):
    saved = tmp_path / "agentic-x.json"
    saved.write_text(json.dumps({"system": "agentic", "k": 1, "results": [
        {"id": "g1", "question": "q", "answer": "The fee is 0.40% [1].", "trace": [], "retrieved": [{"file": "kaf.pdf", "page": 1}]}]}))
    code = main([str(saved)], judge=judge(reply(("fee", True, ["fee 0.40%"]))), search=lambda q, k: [KAF], results_dir=tmp_path)
    report = json.loads((tmp_path / "grounding-agentic-x.json").read_text(encoding="utf-8"))
    assert code == 0 and report["summary"]["grounded"] == 1
