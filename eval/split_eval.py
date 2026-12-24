"""Measure the splitter alone: does each half of a two-part question go to the right tool, whichever half is asked first?

Each case has a word that belongs only to the client data half (sql_word) and one that belongs only to the documents
half (docs_word). A case passes if each word is in its own half and not in the other. A "chained" case must also have
the <RESULT> placeholder in the documents half; the others must not.

Run (needs the gateway):
    python -m eval.split_eval                  # the questions used while fixing it
    python -m eval.split_eval split_holdout    # written at the same time, not looked at until the end
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
WORKERS = 4
PLACEHOLDER = "<RESULT>"


def load_cases(name: str = "split_golden") -> list[dict]:
    return [json.loads(line) for line in (HERE / f"{name}.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]


def score(case: dict, docs_question: str, sql_question: str) -> bool:
    docs, sql = docs_question.lower(), sql_question.lower()
    return (case["sql_word"] in sql and case["docs_word"] in docs
            and case["sql_word"] not in docs and case["docs_word"] not in sql
            and (PLACEHOLDER in docs_question) == case.get("chained", False))


def summarize(records: list[dict]) -> dict:
    def passed(rows: list[dict]) -> str:
        return f"{sum(r['ok'] for r in rows)}/{len(rows)}"

    return {"passed": passed(records), **{f"{f}_first": passed([r for r in records if r["first"] == f]) for f in ("docs", "sql")}}


def run(name: str) -> dict:
    from app.graph.router import split_question

    def one(case: dict) -> dict:
        docs, sql = split_question(case["question"])
        return {"id": case["id"], "first": case["first"], "question": case["question"], "docs": docs, "sql": sql,
                "ok": score(case, docs, sql)}

    with ThreadPoolExecutor(WORKERS) as pool:
        records = list(pool.map(one, load_cases(name)))
    return {"summary": summarize(records), "records": records}


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "split_golden"
    report = run(name)
    for r in report["records"]:
        print(r["id"], "ok  " if r["ok"] else "FAIL", f"docs: {r['docs']} | sql: {r['sql']}")
    (HERE / "results" / f"{name}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(report["summary"])
