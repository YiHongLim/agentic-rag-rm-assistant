import csv

import pytest

from app.sql.schema import ALLOWED_TABLES
from app.sql.seed import build_database
from app.sql.view import main, render_table, table_names


@pytest.fixture
def db(tmp_path):
    return build_database(tmp_path / "rm.sqlite")


def test_lists_the_allowed_tables_with_row_counts(db):
    assert [name for name, _ in table_names(db)] == sorted(ALLOWED_TABLES)
    assert dict(table_names(db))["clients"] == 20


def test_render_table_shows_a_header_and_limited_rows(db):
    text = render_table(db, "clients", limit=3)
    lines = text.splitlines()
    assert lines[0].split()[:2] == ["client_id", "name"]
    assert len(lines) == 1 + 1 + 3 + 1  # header, rule, 3 rows, footer
    assert "3 of 20 rows" in lines[-1]


def test_only_allowed_tables_can_be_shown(db):
    with pytest.raises(ValueError, match="Unknown table"):
        render_table(db, "sqlite_master")
    with pytest.raises(ValueError, match="Unknown table"):
        render_table(db, "clients; DROP TABLE clients")


def test_main_prints_the_table_list_without_arguments(db, capsys):
    assert main(["--db", str(db)]) == 0
    out = capsys.readouterr().out
    assert "clients" in out and "20" in out


def test_main_exports_a_csv(db, tmp_path):
    target = tmp_path / "clients.csv"
    assert main(["clients", "--db", str(db), "--csv", str(target)]) == 0
    rows = list(csv.reader(target.open(encoding="utf-8-sig")))
    assert rows[0][:2] == ["client_id", "name"] and len(rows) == 21


def test_viewer_is_read_only(db):
    from app.sql.view import _connect

    with pytest.raises(Exception):
        _connect(db).execute("DELETE FROM clients")


def test_missing_database_is_a_clear_error(tmp_path, capsys):
    assert main(["--db", str(tmp_path / "nope.sqlite")]) == 2
    assert "python -m app.sql.seed" in capsys.readouterr().err
