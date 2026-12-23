from eval.router_eval import load_cases, summarize
from app.graph.router import ROUTES


def record(expected, actual, advice=False):
    return {"id": "x", "question": "q", "expected": expected, "actual": actual, "advice": advice, "seconds": 1.0}


def test_summarize_counts_accuracy_per_route_and_advice():
    summary = summarize([
        record("docs", "docs"),
        record("sql", "docs"),
        record("out_of_scope", "out_of_scope", advice=True),
        record("out_of_scope", "sql", advice=True),
    ])
    assert summary["accuracy"] == "2/4"
    assert summary["per_route"] == {"docs": "1/1", "sql": "0/1", "both": "0/0", "out_of_scope": "1/2"}
    assert summary["advice_declined"] == "1/2"
    assert summary["confusions"] == {"sql -> docs": 1, "out_of_scope -> sql": 1}


def test_golden_set_is_well_formed():
    cases = load_cases()
    assert len({c["id"] for c in cases}) == len(cases)
    assert {c["route"] for c in cases} == set(ROUTES)
    assert all(c["route"] == "out_of_scope" for c in cases if c.get("advice"))
