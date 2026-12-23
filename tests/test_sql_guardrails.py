import json
from pathlib import Path

import pytest

from app.sql.guardrails import MAX_ROWS, GuardrailError, validate_sql


@pytest.mark.parametrize("sql", [
    "SELECT name FROM clients",
    "select c.name, sum(h.market_value_chf) from clients c join portfolios p on p.client_id = c.client_id "
    "join holdings h on h.portfolio_id = p.portfolio_id group by c.client_id order by 2 desc limit 3",
    "WITH t AS (SELECT client_id FROM portfolios) SELECT COUNT(*) FROM t",
    "SELECT name FROM clients UNION SELECT name FROM instruments",
    "SELECT name FROM clients WHERE client_id IN (SELECT client_id FROM portfolios);",
])
def test_allows_read_only_queries(sql):
    assert validate_sql(sql)


@pytest.mark.parametrize("sql", [
    "DELETE FROM clients",
    "UPDATE clients SET name = 'x'",
    "INSERT INTO clients (name) VALUES ('x')",
    "DROP TABLE clients",
    "CREATE TABLE x AS SELECT * FROM clients",
    "ALTER TABLE clients ADD COLUMN x TEXT",
    "PRAGMA table_info(clients)",
    "ATTACH DATABASE 'x.db' AS x",
    "VACUUM",
    "SELECT name FROM clients; DROP TABLE clients",
    "WITH t AS (SELECT 1) DELETE FROM clients",
    "SELECT * FROM sqlite_master",
    "SELECT * FROM main.clients",
    "SELECT * FROM secrets",
    "SELECT * FROM clients, pragma_table_info('clients')",
    "SELECT name FROM clients WHERE client_id IN (SELECT rootpage FROM sqlite_master)",
    "WITH sqlite_master AS (SELECT 1) SELECT * FROM sqlite_master",
    "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n) SELECT x FROM n, clients",
    "SELECT load_extension('evil') FROM clients",
    "SELECT 1234567 AS total_aum",  # a number that comes from no table is not a result
    "not sql at all (",
    "",
])
def test_rejects_everything_else(sql):
    with pytest.raises(GuardrailError):
        validate_sql(sql)


def test_adds_a_row_limit_when_missing():
    assert validate_sql("SELECT name FROM clients").endswith(f"LIMIT {MAX_ROWS}")


@pytest.mark.parametrize("limit", ["100000", "-1", "50 + 100000"])
def test_caps_large_or_unbounded_limits(limit):
    assert validate_sql(f"SELECT name FROM clients LIMIT {limit}").endswith(f"LIMIT {MAX_ROWS}")


def test_keeps_a_smaller_limit_and_drops_comments():
    out = validate_sql("SELECT name FROM clients -- ; DROP TABLE clients\nLIMIT 3")
    assert out.endswith("LIMIT 3") and "DROP" not in out


# ---------- totals that count rows more than once ----------

TRADES_AND_HOLDINGS = (
    "FROM transactions t JOIN portfolios p ON t.portfolio_id = p.portfolio_id "
    "JOIN holdings h ON h.portfolio_id = p.portfolio_id "
)


@pytest.mark.parametrize("sql", [
    f"SELECT SUM(t.amount_chf) {TRADES_AND_HOLDINGS} WHERE t.side = 'BUY'",
    f"SELECT AVG(t.amount_chf) {TRADES_AND_HOLDINGS}",
    f"SELECT COUNT(*) {TRADES_AND_HOLDINGS}",
    f"SELECT SUM(DISTINCT t.amount_chf) {TRADES_AND_HOLDINGS}",  # would drop equal amounts, so also wrong
    f"SELECT p.name {TRADES_AND_HOLDINGS} GROUP BY p.name HAVING SUM(h.market_value_chf) > 5",
    "SELECT SUM(amount_chf) FROM transactions, holdings WHERE transactions.portfolio_id = holdings.portfolio_id",
    "SELECT SUM(a.market_value_chf) FROM holdings a JOIN holdings b ON a.portfolio_id = b.portfolio_id",
    f"WITH x AS (SELECT SUM(t.amount_chf) AS n {TRADES_AND_HOLDINGS}) SELECT n FROM x",
])
def test_rejects_totals_that_count_rows_more_than_once(sql):
    with pytest.raises(GuardrailError, match="more than once"):
        validate_sql(sql)


@pytest.mark.parametrize("sql", [
    f"SELECT DISTINCT p.name {TRADES_AND_HOLDINGS}",  # no total
    f"SELECT COUNT(DISTINCT p.client_id) {TRADES_AND_HOLDINGS}",  # repeats do not matter
    f"SELECT MAX(t.amount_chf) {TRADES_AND_HOLDINGS}",
    "SELECT SUM(amount_chf) FROM transactions WHERE portfolio_id IN (SELECT portfolio_id FROM holdings)",
    "SELECT (SELECT SUM(amount_chf) FROM transactions) - (SELECT SUM(market_value_chf) FROM holdings) FROM clients",
    "SELECT r.name, i.name, SUM(CASE WHEN c.risk_profile = 'Growth' THEN h.market_value_chf END) FROM holdings h "
    "JOIN instruments i ON i.instrument_id = h.instrument_id JOIN portfolios p ON p.portfolio_id = h.portfolio_id "
    "JOIN clients c ON c.client_id = p.client_id JOIN relationship_managers r ON r.rm_id = c.rm_id GROUP BY 1, 2",
])
def test_allows_totals_that_count_each_row_once(sql):
    assert validate_sql(sql)


def test_every_reference_query_in_the_eval_passes_the_guardrails():
    golden = Path(__file__).parents[1] / "eval" / "sql_golden.jsonl"
    for line in golden.read_text(encoding="utf-8").splitlines():
        case = json.loads(line)
        if case["sql"]:
            assert validate_sql(case["sql"]), case["id"]
