"""Measure the "both" route: does each half of a two-part question get answered?

Each case has a key that must appear in the database answer (sql_key) and one that must appear in the
document answer (docs_key). Modes:
  split  - the question is split in two first (the current design)
  whole  - each tool gets the whole question (the old behaviour, for comparison)

Run (needs the gateway/Ollama, the index and the database; run in WSL like the graph):
    python -m eval.both_eval split
    python -m eval.both_eval whole
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

GOLDEN = Path(__file__).with_name("both_golden.jsonl")
RESULTS = Path(__file__).parent / "results"


def load_cases(path: Path = GOLDEN) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def score(case: dict, sql_text: str, docs_text: str) -> tuple[bool, bool]:
    """(database half answered, documents half answered): each key is looked for only in its own tool's text."""
    return case["sql_key"] in sql_text, case["docs_key"] in docs_text


def summarize(records: list[dict]) -> dict:
    n = len(records)
    return {
        "sql_part": f"{sum(r['sql_ok'] for r in records)}/{n}",
        "docs_part": f"{sum(r['docs_ok'] for r in records)}/{n}",
        "both_parts": f"{sum(r['sql_ok'] and r['docs_ok'] for r in records)}/{n}",
        "avg_seconds": round(sum(r["seconds"] for r in records) / n, 2),
    }


def run(mode: str) -> dict:
    from app.graph import router
    from app.graph.build import build_graph
    from app.graph.router import Route

    split = router.split_question if mode == "split" else (lambda q: (q, q))
    # The route is fixed to "both": this measures the split and the tools, not the router.
    graph = build_graph(classify=lambda q: Route("both", "eval"), split=split)
    records = []
    for case in load_cases():
        started = time.perf_counter()
        state = graph.invoke({"question": case["question"], "steps": []})
        sql_text = state["sql"].as_text() if state.get("sql") else ""
        docs_text = state["docs"].text if state.get("docs") else ""
        sql_ok, docs_ok = score(case, sql_text, docs_text)
        records.append({"id": case["id"], "question": case["question"], "sql_ok": sql_ok, "docs_ok": docs_ok,
                        "sql_text": sql_text[:200], "docs_text": docs_text[:200],
                        "seconds": round(time.perf_counter() - started, 2)})
        print(f"{case['id']} sql={'ok' if sql_ok else 'MISS'} docs={'ok' if docs_ok else 'MISS'}")
    return {"mode": mode, "summary": summarize(records), "records": records}


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "split"
    report = run(mode)
    (RESULTS / f"both-{mode}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(report["summary"])
