import sqlite3

import pytest

from app import llm
from app.sql.guardrails import MAX_ROWS
from app.sql.seed import build_database
from app.sql.tool import MAX_RETRIES, ask, execute, extract_sql


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    return build_database(tmp_path_factory.mktemp("sql") / "rm (test) db.sqlite")


def script(monkeypatch, *replies):
    """The LLM returns the given replies in order; returns the prompts it was sent."""
    prompts, queue = [], list(replies)

    def fake(prompt, *, system=None, temperature=0.0, max_tokens=1024):
        prompts.append((system or "") + "\n" + prompt)
        return queue.pop(0)

    monkeypatch.setattr(llm, "complete", fake)
    return prompts


def count(db, table="clients"):
    con = sqlite3.connect(db)
    try:
        return con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    finally:
        con.close()


# ---------- execution (second line of defence, below the parser) ----------

@pytest.mark.parametrize("sql", [
    "DELETE FROM clients",
    "DROP TABLE clients",
    "SELECT * FROM sqlite_master",
    "ATTACH DATABASE ':memory:' AS x",
    "WITH c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) SELECT COUNT(*) FROM c",
])
def test_database_itself_refuses_unsafe_sql_even_without_the_parser(db, sql):
    before = count(db)
    with pytest.raises(sqlite3.Error):
        execute(sql, db)
    assert count(db) == before


def test_execute_stops_a_runaway_query(db):
    sql = "SELECT COUNT(*) FROM transactions a, transactions b, transactions c, transactions d, transactions e"
    with pytest.raises(sqlite3.Error):
        execute(sql, db, timeout_seconds=0.2)


def test_execute_returns_at_most_max_rows(db):
    _, rows = execute("SELECT a.transaction_id FROM transactions a, transactions b", db)
    assert len(rows) == MAX_ROWS


def test_execute_works_with_cte_subquery_and_date_functions(db):
    cols, rows = execute(
        "WITH t AS (SELECT client_id, onboarding_date FROM clients) "
        "SELECT strftime('%Y', onboarding_date) AS year, COUNT(*) AS n FROM (SELECT * FROM t) GROUP BY 1", db)
    assert cols == ["year", "n"] and sum(r[1] for r in rows) == count(db)


# ---------- extracting SQL from model output ----------

def test_extract_sql_handles_fences_and_preamble():
    assert extract_sql("```sql\nSELECT 1\n```\nThis counts.") == "SELECT 1"
    assert extract_sql("Here is the query:\nSELECT name\nFROM clients;") == "SELECT name\nFROM clients;"
    assert extract_sql("DELETE FROM clients") == "DELETE FROM clients"  # left for the guardrails to refuse


# ---------- the tool ----------

def test_ask_runs_the_query_and_answers_only_from_rows(db, monkeypatch):
    prompts = script(monkeypatch, "SELECT COUNT(*) AS clients FROM clients")
    result = ask("How many clients do we have?", db_path=db)
    assert result.ok and result.rows == [(count(db),)]
    assert result.sql.startswith("SELECT COUNT(*)")
    assert str(count(db)) in result.as_text()
    assert len(prompts) == 1 and "risk_profile" in prompts[0]  # one call, with the schema


def test_ask_self_corrects_after_a_database_error(db, monkeypatch):
    prompts = script(monkeypatch, "SELECT nmae FROM clients", "SELECT name FROM clients")
    result = ask("Client names?", db_path=db)
    assert result.ok and len(result.attempts) == 2
    assert "nmae" in prompts[1] and "no such column" in prompts[1]


def test_ask_gives_up_after_the_retry_cap_and_never_writes(db, monkeypatch):
    before = count(db)
    prompts = script(monkeypatch, *["DELETE FROM clients"] * (MAX_RETRIES + 1))
    result = ask("Delete all clients", db_path=db)
    assert not result.ok and result.error and result.rows == []
    assert len(prompts) == MAX_RETRIES + 1 and count(db) == before


def test_ask_declines_when_the_schema_cannot_answer(db, monkeypatch):
    prompts = script(monkeypatch, "NO_QUERY")
    result = ask("What is the IMF growth forecast?", db_path=db)
    assert not result.ok and result.sql is None and len(prompts) == 1
    assert "cannot" in result.as_text().lower()


def test_ask_reports_an_empty_result_plainly(db, monkeypatch):
    script(monkeypatch, "SELECT name FROM clients WHERE name = 'Nobody'")
    result = ask("Find Nobody", db_path=db)
    assert result.ok and result.rows == [] and "no matching" in result.as_text().lower()


def test_missing_database_is_a_clear_error_and_is_not_created(tmp_path):
    missing = tmp_path / "nope.sqlite"
    with pytest.raises(FileNotFoundError, match="app.sql.seed"):
        ask("How many clients?", db_path=missing)
    assert not missing.exists()


def test_double_counted_total_is_sent_back_and_corrected(db, monkeypatch):
    """Real case: the model joined holdings, which repeats every trade once per holding in its portfolio."""
    right = "SELECT SUM(amount_chf) AS total FROM transactions WHERE side = 'BUY'"
    wrong = ("SELECT SUM(t.amount_chf) AS total FROM transactions t JOIN holdings h "
             "ON h.portfolio_id = t.portfolio_id WHERE t.side = 'BUY'")
    prompts = script(monkeypatch, wrong, right)
    result = ask("What is the total amount of BUY transactions?", db_path=db)
    assert result.ok and result.rows == execute(right, db)[1]
    assert len(result.attempts) == 2 and "more than once" in result.attempts[0]["error"]
    assert "holdings" in prompts[1] and "more than once" in prompts[1]
