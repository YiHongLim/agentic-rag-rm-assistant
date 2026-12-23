"""Grounding check: is every claim in an answer backed by the sources the model was given?

The other evals check the key fact and the cited page. An answer can pass both and still add or twist something
("within 7 days" becomes "guaranteed in 7 days", or one fund's fee is given for another fund).

How one answer is checked:
  1. A model lists each claim, says whether the sources support it, and must copy the words that prove it.
  2. Code checks that those words really are in a source, allowing for clutter in the extracted PDF text.
  3. Code checks that every number in the answer is in a source. A sentence about one fund must get its numbers from
     that fund's own file: a chunk often does not name its fund, so the judge alone can mix up two funds.
Outcomes: "grounded" (everything passes), "ungrounded" (a claim or number failed), "unconfirmed" (the judge passed a
claim, but its quote could not be matched: a person should look). Only the first counts as grounded.

Test the judge first, on answers with a known verdict (half are deliberately twisted):
  python -m eval.grounding_eval --check-judge
Then score saved answers. The app is not run again; the last search is repeated to get the source text:
  python -m eval.grounding_eval eval/results/agentic-gpt4omini.json

Grounded does not mean correct or complete: an answer can be faithful to the wrong page.
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from app import llm
from app.ingest.index import get_collection
from app.ingest.titles import source_label
from app.rag.baseline import Hit, retrieve
from app.rag.retrievers import hybrid_retrieve
from eval.metrics import _NUMBER, _number_matches, _squash, is_not_found

RESULTS_DIR = Path(__file__).with_name("results")
JUDGE_CASES = Path(__file__).with_name("grounding_golden.jsonl")  # used to tune the judge
JUDGE_HOLDOUT = Path(__file__).with_name("grounding_holdout.jsonl")  # written afterwards, not used for tuning
WORKERS = 4
QUOTE_MATCH = 0.85  # share of a quote that must be found, in order, in one source
FUND_FILES = {  # words that name a fund -> the start of its file name
    "kaf": "factsheetMYKAFBF",
    "eastspring": "factsheetMYESGDF",
    "amova": "factsheetMYNAMSDEM",
    "principal global multi asset": "en_Principal_Global_Multi_Asset",
}
_COMPARES = re.compile(r"\b(higher|lower|bigger|smaller|larger|more|less|cheaper)\b", re.IGNORECASE)
_ABOUT_SOURCES = re.compile(  # "this is not in the sources" is not a claim a source can prove
    r"\b(not|no)\b.{0,60}\b(sources?|documents?)\b|cannot (advise|give)", re.IGNORECASE)

Judge = Callable[[str, str, list[Hit]], str]  # (question, answer, sources) -> the model's raw reply
Search = Callable[[str, int], list[Hit]]

JUDGE_SYSTEM = """You check whether an answer is faithful to its sources. Use only the sources, never your own knowledge.
Split the answer into its factual claims. For each claim decide whether the sources support ALL of it.
Not supported: a different number, unit or date; a fact about another fund, firm or document (the file name and the text
say which one a source is about); "may" or "should" turned into "must"; an added promise, step, reason or opinion; a
condition that was changed or dropped so that the meaning changes; a conclusion that does not follow.
Supported: the same meaning in other words, and a conclusion that follows directly from supported facts.
Before you decide, write in "added" every detail of the claim that the sources do not state (a condition, an "even if", a
reason, a promise, a different kind of fee, date or subject). If "added" is not empty, "supported" is false.
Skip sentences that only say something is not in the sources or that no advice can be given.
For a supported claim, copy the exact words from the sources that prove it, unchanged, as short quotes.
Reply with JSON only:
{"claims": [{"claim": "...", "added": "", "reason": "...", "supported": true, "quotes": ["exact words from a source"]}]}"""


def ask_judge(question: str, answer: str, hits: list[Hit]) -> str:
    sources = "\n\n".join(f"[{i}] {source_label(h.file, h.page)}\n{h.text}" for i, h in enumerate(hits, start=1))
    prompt = f"Sources:\n\n{sources}\n\nQuestion: {question}\n\nAnswer to check:\n{answer}\n\nJSON:"
    return llm.complete(prompt, system=JUDGE_SYSTEM, temperature=0, max_tokens=1500)


# ---------- the parts done by code ----------

def _funds_named(text: str) -> list[str]:
    return [prefix for words, prefix in FUND_FILES.items() if re.search(rf"\b{words}\b", text.lower())]


def fund_hits(text: str, hits: list[Hit]) -> list[Hit]:
    """If the text names exactly one fund, only that fund's own chunks; otherwise all of them."""
    named = _funds_named(text)
    return [h for h in hits if h.file.startswith(named[0])] if len(named) == 1 else hits


def quote_in_sources(quote: str, hits: list[Hit]) -> bool:
    """Is (nearly) all of the quote in one source, in order? PDF text often has other words in the middle of a line."""
    wanted = _squash(re.sub(r"[\"'“”‘’]|\.{3}|…", "", quote))
    numbers = [m.group(0).strip() for m in _NUMBER.finditer(quote)]
    if not wanted:
        return False
    for h in hits:
        text = _squash(re.sub(r"[\"'“”‘’]", "", h.text))
        blocks = difflib.SequenceMatcher(None, wanted, text, autojunk=False).get_matching_blocks()
        found = sum(b.size for b in blocks if b.size >= min(5, len(wanted)))
        if found >= QUOTE_MATCH * len(wanted) and all(_number_matches(n, h.text) for n in numbers):
            return True
    return False


def missing_numbers(answer: str, hits: list[Hit]) -> list[str]:
    """Numbers in the answer that no source contains (compared as numbers, so 0.4% equals 0.40%).

    A sentence that names one fund is compared with that fund's own file only.
    """
    text = re.sub(r"\[[\d,\s]+\]", " ", answer)  # source markers like [1] are not claims
    text = re.sub(r"(?m)^\s*\d+\.\s", " ", text)  # nor are the numbers of a numbered list
    missing = []
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", text):
        sources = fund_hits(sentence, hits)
        for m in _NUMBER.finditer(sentence):
            n = m.group(0).strip()
            if not any(_number_matches(n, f"{h.file} {h.text}") for h in sources):
                missing.append(n)
    return missing


def _parse_claims(raw: str) -> list[dict] | None:
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    try:
        claims = json.loads(match.group(0))["claims"] if match else None
    except (json.JSONDecodeError, KeyError, TypeError):
        return None
    if not isinstance(claims, list) or not claims:
        return None
    if not all(isinstance(c, dict) and isinstance(c.get("supported"), bool) for c in claims):
        return None
    return claims


# ---------- one answer ----------

def check_answer(question: str, answer: str, hits: list[Hit], judge: Judge = ask_judge) -> dict:
    if is_not_found(answer) and not re.search(r"\[\d", answer):
        return {"outcome": "nothing_to_check", "claims": [], "problems": []}
    claims = _parse_claims(judge(question, answer, hits))
    if claims is None:
        return {"outcome": "judge_failed", "claims": [], "problems": []}

    wrong = [{"claim": n, "reason": f"the number {n} is not in the sources (or not in that fund's own file)"}
             for n in missing_numbers(answer, hits)]
    unsure = []
    for c in claims:
        claim, quotes = str(c.get("claim", "")), c.get("quotes") if isinstance(c.get("quotes"), list) else []
        if _ABOUT_SOURCES.search(claim):
            continue
        if not c["supported"]:
            wrong.append({"claim": claim, "reason": c.get("reason", "")})
        elif len(_funds_named(answer)) > 1 and _COMPARES.search(claim):
            continue  # "so A is higher" is worked out from two facts, so no single quote can prove it
        elif not quotes or not all(quote_in_sources(str(q), fund_hits(claim, hits)) for q in quotes):
            unsure.append({"claim": claim, "reason": f"passed by the judge, but its quote was not matched: {quotes}"})
    outcome = "ungrounded" if wrong else "unconfirmed" if unsure else "grounded"
    return {"outcome": outcome, "claims": claims, "problems": wrong + unsure}


def summarize_grounding(rows: list[dict]) -> dict:
    n = Counter(r["outcome"] for r in rows)
    judged = n["grounded"] + n["ungrounded"] + n["unconfirmed"]
    return {
        "judged": judged, "grounded": n["grounded"], "grounded_rate": n["grounded"] / judged if judged else None,
        "ungrounded": n["ungrounded"], "unconfirmed": n["unconfirmed"],
        "nothing_to_check": n["nothing_to_check"], "judge_failed": n["judge_failed"], "sources_changed": n["sources_changed"],
    }


# ---------- saved answers ----------

def saved_sources(row: dict, k: int, search: Search) -> list[Hit] | None:
    """The chunks the model saw, found by repeating the last search. None if the pages no longer match the saved run."""
    queries = [s["query"] for s in row.get("trace") or [] if s.get("step") == "retrieve"]
    orders = [s for s in row.get("trace") or [] if s.get("step") == "rerank"]
    hits = search(queries[-1] if queries else row["question"], orders[-1]["candidates"] if orders else k)
    if orders:  # pick the same passages again instead of asking the model to sort them once more
        hits = [hits[i] for i in orders[-1]["order"] if i < len(hits)]
    same = [(h.file, h.page) for h in hits] == [(r["file"], r["page"]) for r in row["retrieved"]]
    return hits if same else None


def check_saved(saved: dict, judge: Judge, search: Search) -> list[dict]:
    rows = [r for r in saved["results"] if r.get("answer")]
    sources = [saved_sources(r, saved["k"], search) for r in rows]

    def one(pair):
        row, hits = pair
        result = ({"outcome": "sources_changed", "claims": [], "problems": []} if hits is None
                  else check_answer(row["question"], row["answer"], hits, judge))
        return {"id": row["id"], "question": row["question"], "answer": row["answer"], **result}

    with ThreadPoolExecutor(WORKERS) as pool:
        return list(pool.map(one, zip(rows, sources)))


# ---------- testing the judge itself ----------

def load_judge_cases(path: Path = JUDGE_CASES) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def page_chunks(file: str, page: int) -> list[str]:
    """The real, messy text of one page, straight from the index."""
    texts = get_collection().get(where={"$and": [{"file": file}, {"page": page}]})["documents"]
    if not texts:
        raise ValueError(f"{file} page {page} is not in the index")
    return texts


def check_judge(cases: list[dict], judge: Judge, chunks: Callable[[str, int], list[str]] = page_chunks) -> list[dict]:
    """A case either brings its own source text or names a real page."""
    sources = [[Hit(text=t, file=s["file"], page=s["page"], distance=0.0)
                for s in c["sources"] for t in ([s["text"]] if "text" in s else chunks(s["file"], s["page"]))]
               for c in cases]

    def one(pair):
        c, hits = pair
        return {"id": c["id"], "kind": c["kind"], "expected": c["grounded"], "answer": c["answer"],
                **check_answer(c["question"], c["answer"], hits, judge)}

    with ThreadPoolExecutor(WORKERS) as pool:
        return list(pool.map(one, zip(cases, sources)))


def score_judge(rows: list[dict]) -> dict:
    good, bad = [r for r in rows if r["expected"]], [r for r in rows if not r["expected"]]
    return {
        "good": len(good), "good_passed": sum(r["outcome"] == "grounded" for r in good),
        "bad": len(bad), "bad_caught": sum(r["outcome"] == "ungrounded" for r in bad),
        "mistakes": [r["id"] for r in rows if r["outcome"] != ("grounded" if r["expected"] else "ungrounded")],
    }


# ---------- command line ----------

def _print_problems(rows: list[dict]) -> None:
    for r in rows:
        if r["outcome"] in ("ungrounded", "unconfirmed", "judge_failed", "sources_changed"):
            print(f"\n{r['id']}  {r['outcome']}")
            for p in r["problems"]:
                print(f"  - {p['claim']}\n      {p['reason']}")


def main(argv=None, judge: Judge | None = None, search: Search | None = None, results_dir: Path | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    judge = judge or ask_judge
    results_dir = RESULTS_DIR if results_dir is None else results_dir
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="*", type=Path, help="saved answer runs, e.g. eval/results/agentic-gpt4omini.json")
    parser.add_argument("--check-judge", action="store_true", help="test the judge on answers with a known verdict")
    args = parser.parse_args(argv)
    if not args.files and not args.check_judge:
        parser.error("give a results file, or --check-judge")

    reports = {}
    if args.check_judge:
        for name, path in (("grounding-judge", JUDGE_CASES), ("grounding-judge-holdout", JUDGE_HOLDOUT)):
            rows = check_judge(load_judge_cases(path), judge)
            s = score_judge(rows)
            print(f"{path.name}: passed {s['good_passed']}/{s['good']} faithful answers, "
                  f"caught {s['bad_caught']}/{s['bad']} twisted ones. Mistakes: {', '.join(s['mistakes']) or 'none'}")
            reports[name] = (s, rows)
    for path in args.files:
        saved = json.loads(path.read_text(encoding="utf-8"))
        rows = check_saved(saved, judge, search or (retrieve if saved["system"] == "baseline" else hybrid_retrieve))
        s = summarize_grounding(rows)
        print(f"\n=== {path.name}: grounded {s['grounded']}/{s['judged']} | "
              f"ungrounded {s['ungrounded']} | unconfirmed {s['unconfirmed']} | nothing to check {s['nothing_to_check']} | "
              f"judge failed {s['judge_failed']} | sources changed {s['sources_changed']}")
        _print_problems(rows)
        reports[f"grounding-{path.stem}"] = (s, rows)

    results_dir.mkdir(parents=True, exist_ok=True)
    for name, (summary, rows) in reports.items():
        (results_dir / f"{name}.json").write_text(
            json.dumps({"summary": summary, "results": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
