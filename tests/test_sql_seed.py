import sqlite3

from app.sql.schema import ALLOWED_TABLES, ASSET_CLASSES, RISK_PROFILES, describe_schema
from app.sql.seed import AS_OF, build_database


def rows(db, sql):
    con = sqlite3.connect(db)
    try:
        return con.execute(sql).fetchall()
    finally:
        con.close()


def test_database_has_exactly_the_allowlisted_tables_all_filled(tmp_path):
    db = build_database(tmp_path / "rm.sqlite")
    names = {r[0] for r in rows(db, "SELECT name FROM sqlite_master WHERE type='table'")}
    assert names == set(ALLOWED_TABLES)
    assert all(rows(db, f"SELECT COUNT(*) FROM {t}")[0][0] > 0 for t in names)


def test_seed_is_deterministic_and_rebuildable(tmp_path):
    a, b = build_database(tmp_path / "a.sqlite"), build_database(tmp_path / "b.sqlite")
    build_database(a)  # rebuilding over an existing file must not duplicate rows
    for table in ALLOWED_TABLES:
        assert rows(a, f"SELECT * FROM {table}") == rows(b, f"SELECT * FROM {table}")


def test_data_is_consistent(tmp_path):
    db = build_database(tmp_path / "rm.sqlite")
    assert rows(db, "PRAGMA foreign_key_check") == []
    assert {r[0] for r in rows(db, "SELECT risk_profile FROM clients")} <= set(RISK_PROFILES)
    assert {r[0] for r in rows(db, "SELECT asset_class FROM instruments")} <= set(ASSET_CLASSES)
    assert rows(db, "SELECT COUNT(*) FROM holdings WHERE market_value_chf <= 0")[0][0] == 0
    assert rows(db, f"SELECT COUNT(*) FROM transactions WHERE trade_date > '{AS_OF}'")[0][0] == 0


def test_schema_description_lists_tables_columns_and_allowed_values(tmp_path):
    db = build_database(tmp_path / "rm.sqlite")
    text = describe_schema()
    for table in ALLOWED_TABLES:
        assert table in text
        for col in rows(db, f"PRAGMA table_info({table})"):
            assert col[1] in text
    assert all(v in text for v in (*RISK_PROFILES, *ASSET_CLASSES))


def test_schema_text_shows_how_to_match_client_names():
    """Without this the model wrote name = 'Birch', which matches nothing: the stored name is 'Client Birch'."""
    assert "clients.name LIKE '%Birch%'" in describe_schema()


def test_the_model_is_told_that_shares_and_bonds_are_not_funds():
    assert "asset_class LIKE '%Fund'" in describe_schema()
    funds = {a for a in ASSET_CLASSES if a.endswith("Fund")}
    assert funds == {"Equity Fund", "Bond Fund", "Multi Asset Fund"}  # the rule in the prompt must match the data
