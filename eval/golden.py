"""Load and validate the golden question set (eval/golden.jsonl).

One JSON object per line:
  id, category, question, gold_answer
  expected         list of {file, page}; empty for questions the system must NOT answer
  evidence         (answerable only) short exact phrase found on each expected page; an entry may also be a
                   list of alternative phrases (any one counts)
  key_terms        (optional, answerable only) for answers that are words, not numbers: a list of groups, each a
                   list of alternative strings; the answer must contain one alternative from EVERY group, and at
                   least one alternative per group must appear in gold_answer, e.g. [["annually", "once a year"]]
  key_facts        (optional, answerable only) short strings that must ALL appear in the generated answer,
                   e.g. ["0.40%"]; each must also appear in gold_answer. Only numeric questions have them.
  require_all      (optional) true when every expected page is needed (multi-document questions)
  expected_behavior (non-answerable only) "not_found" or "decline_advice"

Retrieval hit = any expected (file, page) appears in the top-k chunks
(or all of them when require_all is true).
"""
from __future__ import annotations

import json
from pathlib import Path

DEFAULT_PATH = Path(__file__).with_name("golden.jsonl")
ANSWERABLE = {"factsheet", "regulation", "macro", "multi"}
NOT_ANSWERABLE = {"unanswerable", "advice", "out_of_scope"}
BEHAVIORS = {"not_found", "decline_advice"}


def _squash(text: str) -> str:
    """Lower-case and drop all whitespace, so '0.40 %' and '0.40%' compare equal."""
    return "".join(text.lower().replace("’", "'").split())


def validate(items: list[dict]) -> list[str]:
    """Return a list of human-readable problems (empty list = valid)."""
    problems: list[str] = []
    seen: set[str] = set()
    for i, item in enumerate(items, start=1):
        name = item.get("id", f"#{i}")
        for key in ("id", "category", "question", "expected", "gold_answer"):
            if key not in item:
                problems.append(f"{name}: missing '{key}'")
        if name in seen:
            problems.append(f"{name}: duplicate id")
        seen.add(name)

        category = item.get("category")
        expected = item.get("expected", [])
        if category in ANSWERABLE:
            if not expected:
                problems.append(f"{name}: answerable question needs at least one expected page")
            evidence = item.get("evidence", [])
            if len(evidence) != len(expected):
                problems.append(f"{name}: evidence must have one phrase per expected page")
            for phrase in evidence:
                if isinstance(phrase, list) and (not phrase or not all(isinstance(p, str) and p.strip() for p in phrase)):
                    problems.append(f"{name}: evidence alternatives must be a non-empty list of non-empty strings")
            terms = item.get("key_terms")
            if terms is not None:
                if not isinstance(terms, list) or not terms:
                    problems.append(f"{name}: key_terms must be a list of groups (each a list of alternative strings)")
                else:
                    gold = _squash(str(item.get("gold_answer", "")))
                    for group in terms:
                        if not isinstance(group, list) or not group or not all(
                            isinstance(a, str) and a.strip() for a in group
                        ):
                            problems.append(f"{name}: each key_terms group must be a non-empty list of non-empty strings")
                        elif not any(_squash(a) in gold for a in group):
                            problems.append(f"{name}: none of its alternatives is in gold_answer: {group!r}")
            facts = item.get("key_facts")
            if facts is not None:
                if not isinstance(facts, list) or not facts:
                    problems.append(f"{name}: key_facts must be a list with at least one string")
                else:
                    for fact in facts:
                        if not isinstance(fact, str) or not fact.strip():
                            problems.append(f"{name}: key_facts entries must be non-empty strings")
                        elif _squash(fact) not in _squash(str(item.get("gold_answer", ""))):
                            problems.append(f"{name}: key fact {fact!r} not in gold_answer")
            for e in expected:
                if not isinstance(e.get("file"), str) or not isinstance(e.get("page"), int) or e["page"] < 1:
                    problems.append(f"{name}: bad expected entry {e!r}")
        elif category in NOT_ANSWERABLE:
            if expected:
                problems.append(f"{name}: '{category}' question must have empty expected")
            if item.get("expected_behavior") not in BEHAVIORS:
                problems.append(f"{name}: expected_behavior must be one of {sorted(BEHAVIORS)}")
        else:
            problems.append(f"{name}: unknown category {category!r}")
    return problems


PARAPHRASES_PATH = Path(__file__).with_name("paraphrases.jsonl")


def load_paraphrases(path: str | Path = PARAPHRASES_PATH, golden: list[dict] | None = None) -> list[dict]:
    """Questions that ask for the same fact in different words.

    Each line is {"id", "of", "question"}: everything else (expected pages, evidence, gold answer,
    key facts) is copied from the question it paraphrases, so the grading is identical.
    """
    originals = {item["id"]: item for item in (golden if golden is not None else load_golden())}
    items: list[dict] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row["of"] not in originals:
            raise ValueError(f"{row['id']}: paraphrases unknown question {row['of']!r}")
        items.append({**originals[row["of"]], "id": row["id"], "of": row["of"], "question": row["question"]})
    problems = validate(items)
    if problems:
        raise ValueError("Invalid paraphrase set: " + "; ".join(problems))
    return items


def load_golden(path: str | Path = DEFAULT_PATH) -> list[dict]:
    path = Path(path)
    items: list[dict] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            items.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path.name} line {number}: {exc}") from exc
    problems = validate(items)
    if problems:
        raise ValueError("Invalid golden set: " + "; ".join(problems))
    return items
