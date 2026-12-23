"""Measure multi-hop questions: the documents part depends on what the database answers.

Example: "What is the management fee of the fund Client Hazel holds the most of?" The database must name the fund
first; only then can its factsheet be searched. The whole app runs, router included.

A case passes if the documents were asked about exactly the right funds ("links") and the answer holds every expected
fact. A case with no links must NOT get a figure: the holding has no document, or the client or fund does not exist.

Run (needs the gateway, the index and the database; run in WSL like the graph):
    python -m eval.multihop_eval                     # the questions used while building it
    python -m eval.multihop_eval multihop_holdout    # written at the same time, not looked at until the end
"""
from __future__ import annotations

import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
WORKERS = 3


def load_cases(name: str = "multihop_golden") -> list[dict]:
    return [json.loads(line) for line in (HERE / f"{name}.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]


def score(case: dict, links: list[str], docs_text: str) -> dict:
    if not case["links"]:
        figure = re.search(r"\d+(\.\d+)?\s*%", docs_text) is not None
        return {"link_ok": not links, "docs_ok": not figure, "ok": not links and not figure}
    link_ok = sorted(links) == sorted(case["links"])
    docs_ok = all(k.lower() in docs_text.lower() for k in case["docs_keys"])
    return {"link_ok": link_ok, "docs_ok": docs_ok, "ok": link_ok and docs_ok}


def summarize(records: list[dict]) -> dict:
    n = len(records)
    return {"passed": f"{sum(r['ok'] for r in records)}/{n}", "right_link": f"{sum(r['link_ok'] for r in records)}/{n}",
            "right_answer": f"{sum(r['docs_ok'] for r in records)}/{n}",
            "avg_seconds": round(sum(r["seconds"] for r in records) / n, 1)}


def run(name: str) -> dict:
    from app.graph.build import build_graph

    graph = build_graph()

    def one(case: dict) -> dict:
        started = time.perf_counter()
        state = graph.invoke({"question": case["question"], "steps": []})
        links = next((s["values"] for s in state["steps"] if s["step"] == "link"), [])
        docs_text = state["docs"].text if state.get("docs") else ""
        return {"id": case["id"], "question": case["question"], "route": state["route"].route, "links": links,
                "sql": state["sql"].sql if state.get("sql") else None, "text": state["response"].text[:600],
                **score(case, links, docs_text), "seconds": round(time.perf_counter() - started, 2)}

    with ThreadPoolExecutor(WORKERS) as pool:
        records = list(pool.map(one, load_cases(name)))
    return {"summary": summarize(records), "records": records}


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "multihop_golden"
    report = run(name)
    for r in report["records"]:
        print(r["id"], "ok  " if r["ok"] else "FAIL", r["route"], r["links"], "|", r["text"].replace("\n", " ")[:260])
    (HERE / "results" / f"{name}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(report["summary"])
