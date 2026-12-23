import json

import pytest

from eval.golden import ANSWERABLE, load_golden, load_paraphrases, validate
from eval.run_eval import main
from app.rag.baseline import Answer


def test_paraphrases_reuse_the_original_answer_but_not_its_wording():
    originals = {i["id"]: i for i in load_golden()}
    paraphrases = load_paraphrases()
    assert len(paraphrases) >= 20
    assert validate(paraphrases) == []
    for p in paraphrases:
        original = originals[p["of"]]
        assert p["id"] == original["id"] + "p"
        assert p["question"] != original["question"]
        for key in ("category", "expected", "evidence", "gold_answer", "key_facts"):
            assert p.get(key) == original.get(key), f"{p['id']}: {key} differs"


def test_only_answerable_questions_are_paraphrased():
    assert {p["category"] for p in load_paraphrases()} <= ANSWERABLE


def test_paraphrase_of_unknown_question_is_an_error(tmp_path):
    path = tmp_path / "p.jsonl"
    path.write_text(json.dumps({"id": "zzp", "of": "zz", "question": "Q?"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="zz"):
        load_paraphrases(path)


def test_run_eval_can_score_the_paraphrase_set(tmp_path):
    def fake(question, k):
        return Answer("I could not find this in the provided documents.", [], [])

    code = main(["--system", "fake", "--set", "paraphrase", "--limit", "4"], systems={"fake": fake}, results_dir=tmp_path)
    assert code == 0
    data = json.loads((tmp_path / "fake-paraphrase.json").read_text(encoding="utf-8"))
    assert data["summary"]["questions"] == 4
    assert all(r["id"].endswith("p") for r in data["results"])
