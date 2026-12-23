import pytest

from app.sql.guardrails import validate_sql
from app.sql.seed import build_database
from app.sql.tool import execute
from eval.sql_eval import load_cases, rows_match


def test_rows_match_ignores_order_extra_columns_and_float_noise():
    expected = [("Client Alder", 10.0), ("Client Birch", 20.0)]
    actual = [(2, "Client Birch", 20.0000001), (1, "Client Alder", 10)]
    assert rows_match(expected, actual)


@pytest.mark.parametrize("actual", [
    [("Client Alder", 10.0)],                                              # a row missing
    [("Client Alder", 10.0), ("Client Birch", 20.0), ("Client Cedar", 1)],  # a row too many
    [("Client Alder", 10.0), ("Client Birch", 21.0)],                       # a wrong number
    [("Client Alder", 10.0), ("Client Alder", 10.0)],                       # one row used twice
])
def test_rows_match_rejects_wrong_results(actual):
    assert not rows_match([("Client Alder", 10.0), ("Client Birch", 20.0)], actual)


def test_every_reference_query_passes_the_guardrails_and_returns_rows(tmp_path):
    db = build_database(tmp_path / "rm.sqlite")
    cases = load_cases()
    assert len(cases) >= 15 and len({c["id"] for c in cases}) == len(cases)
    for case in cases:
        if case["sql"] is not None:
            _, rows = execute(validate_sql(case["sql"]), db)
            assert rows and rows[0][0] is not None, case["id"]
