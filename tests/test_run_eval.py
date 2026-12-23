import json

from app.rag.baseline import TOP_K, Answer
from eval.run_eval import format_row, main

SUMMARY = {
    "hit_rate": 0.8333, "mrr": 0.6, "handled": 5, "not_answerable": 7,
    "avg_latency": 12.34, "avg_llm_calls": 1.0,
}


def test_format_row_matches_results_table_columns():
    row = format_row("Baseline RAG", SUMMARY)
    assert row == "| Baseline RAG | 0.83 | 0.60 | 5/7 | 12.3s | 1.0 |"


def test_format_row_retrieval_only_shows_na():
    row = format_row("Baseline (retrieval only)", {**SUMMARY, "handled": None, "avg_llm_calls": 0.0})
    assert "| n/a |" in row


def test_main_runs_a_system_writes_json_and_prints_row(tmp_path, capsys):
    def fake(question, k):
        return Answer("I could not find this in the provided documents.", [], [])

    code = main(["--system", "fake", "--limit", "5"], systems={"fake": fake}, results_dir=tmp_path)
    assert code == 0

    out = capsys.readouterr().out
    assert "| fake |" in out
    assert "Hit rate" in out  # table header printed

    data = json.loads((tmp_path / "fake.json").read_text(encoding="utf-8"))
    assert data["system"] == "fake" and data["k"] == TOP_K
    assert data["summary"]["questions"] == 5
    assert len(data["results"]) == 5


def test_main_retrieval_only_writes_a_separate_file(tmp_path, monkeypatch):
    monkeypatch.setattr("eval.run_eval.retrieve", lambda q, k: [])
    code = main(["--system", "baseline", "--retrieval-only", "--limit", "3"], results_dir=tmp_path)
    assert code == 0
    assert (tmp_path / "baseline-retrieval.json").exists()


def test_tag_keeps_a_run_from_overwriting_earlier_results(tmp_path):
    def fake(question, k):
        return Answer("I could not find this in the provided documents.", [], [])

    main(["--system", "fake", "--limit", "2"], systems={"fake": fake}, results_dir=tmp_path)
    main(["--system", "fake", "--limit", "2", "--tag", "gpt4omini"], systems={"fake": fake}, results_dir=tmp_path)
    assert (tmp_path / "fake.json").exists()
    assert (tmp_path / "fake-gpt4omini.json").exists()
    data = json.loads((tmp_path / "fake-gpt4omini.json").read_text(encoding="utf-8"))
    assert data["tag"] == "gpt4omini"


def test_main_unknown_system_is_an_error(tmp_path, capsys):
    code = main(["--system", "nope"], systems={"fake": lambda q, k: None}, results_dir=tmp_path)
    assert code == 2
    assert "Unknown system" in capsys.readouterr().err
