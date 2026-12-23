from collections import Counter
from pathlib import Path

import pytest

from app.ingest.pdf_loader import load_pdf
from eval.golden import ANSWERABLE, load_golden, validate

PDF_DIR = Path("data/pdfs")


def test_golden_file_is_valid_and_balanced():
    items = load_golden()
    assert 25 <= len(items) <= 30
    counts = Counter(i["category"] for i in items)
    assert counts["unanswerable"] >= 4  # eval table needs "unanswerable handled"
    assert counts["advice"] >= 2  # hard rule: decline personalised advice
    assert counts["multi"] >= 1
    assert sum(counts[c] for c in ANSWERABLE) >= 20


def test_validate_catches_common_mistakes():
    good = {
        "id": "x1", "category": "factsheet", "question": "Q?", "gold_answer": "A",
        "expected": [{"file": "a.pdf", "page": 1}], "evidence": ["phrase"],
    }
    assert validate([good]) == []

    no_evidence = {**good, "id": "x2", "evidence": []}
    bad_page = {**good, "id": "x3", "expected": [{"file": "a.pdf", "page": 0}]}
    advice_with_pages = {**good, "id": "x4", "category": "advice", "expected_behavior": "decline_advice"}
    no_behavior = {**good, "id": "x5", "category": "unanswerable", "expected": []}
    unknown = {**good, "id": "x6", "category": "poetry"}
    problems = validate([good, good, no_evidence, bad_page, advice_with_pages, no_behavior, unknown])
    text = " | ".join(problems)
    assert "duplicate id" in text
    assert "evidence must have one phrase" in text
    assert "bad expected entry" in text
    assert "must have empty expected" in text
    assert "expected_behavior" in text
    assert "unknown category" in text


def test_key_facts_must_be_non_empty_strings_and_appear_in_the_gold_answer():
    good = {
        "id": "x1", "category": "factsheet", "question": "Q?", "gold_answer": "0.40% per annum",
        "expected": [{"file": "a.pdf", "page": 1}], "evidence": ["phrase"], "key_facts": ["0.40%"],
    }
    assert validate([good]) == []
    bad_type = {**good, "id": "x2", "key_facts": "0.40%"}
    empty = {**good, "id": "x3", "key_facts": [""]}
    not_in_gold = {**good, "id": "x4", "key_facts": ["9.99%"]}
    text = " | ".join(validate([bad_type, empty, not_in_gold]))
    assert "key_facts must be a list" in text
    assert "x3" in text
    assert "not in gold_answer" in text


def test_real_golden_set_has_key_facts_for_the_numeric_questions():
    items = load_golden()
    with_facts = [i for i in items if i.get("key_facts")]
    assert len(with_facts) >= 10
    assert all(i["category"] in ANSWERABLE for i in with_facts)


@pytest.mark.skipif(not PDF_DIR.is_dir() or not list(PDF_DIR.glob("*.pdf")), reason="source PDFs not downloaded")
def test_every_expected_page_contains_its_evidence_phrase():
    cache: dict[str, dict[int, str]] = {}
    problems = []
    for item in load_golden():
        for exp, phrase in zip(item["expected"], item.get("evidence", [])):
            file = exp["file"]
            if file not in cache:
                path = PDF_DIR / file
                cache[file] = {p.page: " ".join(p.text.split()) for p in load_pdf(path)} if path.exists() else {}
            page_text = cache[file].get(exp["page"])
            if page_text is None:
                problems.append(f"{item['id']}: {file} page {exp['page']} not found")
            elif " ".join(phrase.split()) not in page_text:
                problems.append(f"{item['id']}: phrase not on {file} p{exp['page']}: {phrase!r}")
    assert problems == []


def test_key_terms_must_be_groups_of_strings_tied_to_the_gold_answer():
    good = {
        "id": "x1", "category": "regulation", "question": "q", "gold_answer": "Reviewed at least annually by the board",
        "expected": [{"file": "a.pdf", "page": 1}], "evidence": ["phrase"], "key_terms": [["annually", "once a year"], ["board"]],
    }
    not_list = {**good, "id": "x2", "key_terms": "annually"}
    empty_group = {**good, "id": "x3", "key_terms": [[]]}
    blank = {**good, "id": "x4", "key_terms": [[""]]}
    invented = {**good, "id": "x5", "key_terms": [["monthly", "weekly"]]}
    assert validate([good]) == []
    text = " ".join(validate([not_list, empty_group, blank, invented]))
    assert "key_terms must be a list" in text
    assert "x3" in text and "x4" in text
    assert "x5" in text and "none of its alternatives is in gold_answer" in text


def test_evidence_may_be_a_list_of_alternatives():
    item = {
        "id": "x1", "category": "regulation", "question": "q", "gold_answer": "g",
        "expected": [{"file": "a.pdf", "page": 1}], "evidence": [["one phrase", "another phrase"]],
    }
    assert validate([item]) == []
    assert any("evidence" in p for p in validate([{**item, "evidence": [[]]}]))


def test_real_golden_set_has_key_terms_for_the_regulation_questions():
    items = load_golden()
    regulation = [i for i in items if i["category"] == "regulation"]
    assert regulation and all(i.get("key_terms") for i in regulation)
