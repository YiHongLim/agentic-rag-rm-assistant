"""Measure the SQL tool: does the model's query return the same data as a hand-written reference query?

A case with "sql": null must be declined (document question, advice, write request).

Run:  python -m eval.sql_eval
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from app.sql.seed import build_database
from app.sql.tool import ask, execute

GOLDEN = Path(__file__).with_name("sql_golden.jsonl")
RESULTS = Path(__file__).parent / "results" / "sql.json"


def load_cases(path: Path = GOLDEN) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _norm(value: object) -> object:
    return round(float(value), 2) if isinstance(value, (int, float)) else value


def rows_match(expected: list[tuple], actual: list[tuple]) -> bool:
    """Same number of rows, and each expected row's values all appear in its own actual row."""
    if len(expected) != len(actual):
        return False
    left = [[_norm(v) for v in row] for row in actual]
    for row in expected:
        wanted = [_norm(v) for v in row]
        for i, candidate in enumerate(left):
            if all(v in candidate for v in wanted):
                del left[i]
                break
        else:
            return False
    return True


def run() -> dict:
    db = build_database()  # fresh, deterministic data for every run
    records = []
    for case in load_cases():
        started = time.perf_counter()
        result = ask(case["question"], db_path=db)
        seconds = time.perf_counter() - started
        if case["sql"] is None:
            passed = not result.ok
        else:
            passed = result.ok and rows_match(execute(case["sql"], db)[1], result.rows)
        records.append({
            "id": case["id"], "question": case["question"], "should_decline": case["sql"] is None,
            "passed": passed, "seconds": round(seconds, 2), "attempts": result.attempts,
            "rows": result.rows[:10],
        })
        print(f"{case['id']} {'ok  ' if passed else 'FAIL'} {len(result.attempts)} call(s) {seconds:.1f}s")

    answerable = [r for r in records if not r["should_decline"]]
    declines = [r for r in records if r["should_decline"]]
    return {
        "summary": {
            "correct_results": f"{sum(r['passed'] for r in answerable)}/{len(answerable)}",
            "declined_correctly": f"{sum(r['passed'] for r in declines)}/{len(declines)}",
            "avg_seconds": round(sum(r["seconds"] for r in records) / len(records), 2),
            "avg_llm_calls": round(sum(len(r["attempts"]) for r in records) / len(records), 2),
        },
        "records": records,
    }


if __name__ == "__main__":
    report = run()
    RESULTS.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(report["summary"])
