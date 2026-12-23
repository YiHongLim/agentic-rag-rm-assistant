"""Re-score saved eval answers with the current grading rules. No LLM calls, no files written.

When a grading rule changes, this shows what the change does to results already measured: which verdicts
flip and what the new totals are, so a "better" metric is never mistaken for a better system.

    python -m eval.rescore                      # every saved baseline / hybrid / agentic results file
    python -m eval.rescore eval/results/agentic-gpt4omini.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval.golden import load_golden, load_paraphrases
from eval.metrics import grade_text

RESULTS_DIR = Path(__file__).with_name("results")
FIELDS = ("answer_correct", "terms_correct", "handled")


def _tally(verdicts: dict[str, list]) -> dict:
    out = {}
    for name, values in (("facts", verdicts["answer_correct"]), ("terms", verdicts["terms_correct"]),
                         ("handled", verdicts["handled"])):
        checked = [v for v in values if v is not None]
        out[f"{name}_checked"] = len(checked)
        out[f"{name}_correct"] = sum(1 for v in checked if v)
    return out


def rescore(saved: dict, items: list[dict]) -> dict:
    """Grade every saved answer again. Rows with no saved answer (retrieval-only runs) or an unknown id are skipped."""
    by_id = {item["id"]: item for item in items}
    old: dict[str, list] = {f: [] for f in FIELDS}
    new: dict[str, list] = {f: [] for f in FIELDS}
    changes = []
    for row in saved.get("results", []):
        item = by_id.get(row.get("id"))
        if item is None or not row.get("answer"):
            continue
        graded = grade_text(item, row["answer"], len(row.get("citations") or []))
        for field in FIELDS:
            old[field].append(row.get(field))
            new[field].append(graded[field])
            was = row.get(field)
            if was is not None and graded[field] is not None and was != graded[field]:
                changes.append({"id": row["id"], "field": field, "old": was, "new": graded[field]})
    return {"old": _tally(old), "new": _tally(new), "changes": changes}


def rescore_file(path: str | Path, items: list[dict]) -> dict:
    return rescore(json.loads(Path(path).read_text(encoding="utf-8")), items)


def _default_files() -> list[Path]:
    files = []
    for prefix in ("baseline", "hybrid", "agentic"):
        files += sorted(p for p in RESULTS_DIR.glob(f"{prefix}*.json") if "retrieval" not in p.name)
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="*", type=Path, help="results files (default: all saved answer runs)")
    args = parser.parse_args()

    golden = load_golden()
    items = golden + load_paraphrases(golden=golden)
    print(f"{'file':38} {'facts old->new':>15} {'terms new':>10} {'handled old->new':>17}  changed")
    for path in args.files or _default_files():
        r = rescore_file(path, items)
        o, n = r["old"], r["new"]
        facts = f"{o['facts_correct']}/{o['facts_checked']}->{n['facts_correct']}/{n['facts_checked']}"
        terms = f"{n['terms_correct']}/{n['terms_checked']}"
        handled = f"{o['handled_correct']}/{o['handled_checked']}->{n['handled_correct']}/{n['handled_checked']}"
        changed = ", ".join(f"{c['id']}:{c['field']}" for c in r["changes"]) or "-"
        print(f"{path.name:38} {facts:>15} {terms:>10} {handled:>17}  {changed}")


if __name__ == "__main__":
    main()
