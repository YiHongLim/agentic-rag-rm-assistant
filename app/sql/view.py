"""Look at the synthetic client database without writing any SQL.

    python -m app.sql.view                          list the tables with their row counts
    python -m app.sql.view clients                  print a table (first 20 rows)
    python -m app.sql.view holdings --limit 50
    python -m app.sql.view clients --csv clients.csv   save a table as a CSV that Excel opens

Read-only: the file is opened with mode=ro, and only the allowlisted tables can be named.
"""
from __future__ import annotations

import argparse
import csv
import sqlite3
import sys
from pathlib import Path

from app.sql.schema import ALLOWED_TABLES, DEFAULT_SQL_DB


def _connect(db_path: str | Path) -> sqlite3.Connection:
    path = Path(db_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"No database at {path}. Build it with: python -m app.sql.seed")
    return sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)


def _checked(table: str) -> str:
    if table not in ALLOWED_TABLES:
        raise ValueError(f"Unknown table '{table}'. Choose from: {', '.join(sorted(ALLOWED_TABLES))}")
    return table  # safe to put in SQL: it is one of our own constant names


def table_names(db_path: str | Path) -> list[tuple[str, int]]:
    con = _connect(db_path)
    try:
        return [(t, con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]) for t in sorted(ALLOWED_TABLES)]
    finally:
        con.close()


def render_table(db_path: str | Path, table: str, limit: int = 20) -> str:
    table = _checked(table)
    con = _connect(db_path)
    try:
        cursor = con.execute(f"SELECT * FROM {table} LIMIT ?", (limit,))
        columns = [d[0] for d in cursor.description]
        rows = cursor.fetchall()
        total = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    finally:
        con.close()
    cells = [[("-" if v is None else f"{v:,.2f}" if isinstance(v, float) else str(v)) for v in row] for row in rows]
    widths = [max(len(c), *(len(r[i]) for r in cells)) if cells else len(c) for i, c in enumerate(columns)]
    lines = ["  ".join(c.ljust(w) for c, w in zip(columns, widths)), "  ".join("-" * w for w in widths)]
    lines += ["  ".join(v.ljust(w) for v, w in zip(row, widths)) for row in cells]
    lines.append(f"({len(rows)} of {total} rows)")
    return "\n".join(lines)


def export_csv(db_path: str | Path, table: str, target: str | Path) -> int:
    table = _checked(table)
    con = _connect(db_path)
    try:
        cursor = con.execute(f"SELECT * FROM {table}")
        rows = cursor.fetchall()
        with Path(target).open("w", newline="", encoding="utf-8-sig") as f:  # utf-8-sig so Excel reads it correctly
            writer = csv.writer(f)
            writer.writerow([d[0] for d in cursor.description])
            writer.writerows(rows)
        return len(rows)
    finally:
        con.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="View the synthetic client database (read-only).")
    parser.add_argument("table", nargs="?", help="a table to print; leave out to list the tables")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--csv", help="save the whole table to this CSV file instead of printing")
    parser.add_argument("--db", default=str(DEFAULT_SQL_DB))
    args = parser.parse_args(argv)
    try:
        if args.table is None:
            for name, count in table_names(args.db):
                print(f"{name:<24}{count:>5} rows")
        elif args.csv:
            print(f"Saved {export_csv(args.db, args.table, args.csv)} rows to {args.csv}")
        else:
            print(render_table(args.db, args.table, args.limit))
    except (FileNotFoundError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
