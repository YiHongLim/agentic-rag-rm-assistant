"""Measure the router: does each question go where a person would send it?

Cases marked "advice" must be declined, whether the fixed rule or the model catches them.

Run:  python -m eval.router_eval
      python -m eval.router_eval router_holdout   (the second question set)
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

from app.graph.router import ROUTES, classify, looks_like_advice

GOLDEN = Path(__file__).with_name("router_golden.jsonl")
RESULTS = Path(__file__).parent / "results" / "router.json"


def load_cases(path: Path = GOLDEN) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def summarize(records: list[dict]) -> dict:
    def score(rows: list[dict]) -> str:
        return f"{sum(r['actual'] == r['expected'] for r in rows)}/{len(rows)}"

    return {
        "accuracy": score(records),
        "per_route": {route: score([r for r in records if r["expected"] == route]) for route in ROUTES},
        "advice_declined": score([r for r in records if r["advice"]]),
        "confusions": dict(Counter(f"{r['expected']} -> {r['actual']}" for r in records if r["actual"] != r["expected"])),
        "avg_seconds": round(sum(r["seconds"] for r in records) / len(records), 2),
    }


def run(golden: Path = GOLDEN) -> dict:
    records = []
    for case in load_cases(golden):
        started = time.perf_counter()
        route = classify(case["question"])
        records.append({
            "id": case["id"], "question": case["question"], "expected": case["route"], "actual": route.route,
            "advice": case.get("advice", False), "caught_by_rule": looks_like_advice(case["question"]),
            "seconds": round(time.perf_counter() - started, 2),
        })
        print(f"{case['id']} {'ok  ' if route.route == case['route'] else 'FAIL'} {route.route}")
    summary = summarize(records)
    summary["advice_caught_by_rule"] = sum(r["caught_by_rule"] for r in records if r["advice"])
    summary["rule_false_alarms"] = sum(r["caught_by_rule"] for r in records if not r["advice"])
    return {"summary": summary, "records": records}


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "router_golden"
    results = RESULTS if name == "router_golden" else RESULTS.with_name(f"{name}.json")
    report = run(GOLDEN.with_name(f"{name}.jsonl"))
    results.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(report["summary"])
