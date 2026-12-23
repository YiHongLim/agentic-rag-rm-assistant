"""First line of defence: parse model-written SQL and allow only a bounded read of the allowlisted tables.

It also refuses one kind of allowed but wrong query: a total that counts rows more than once.

What runs is the SQL re-generated from the parsed tree, so what was checked is what is executed.
The second line of defence is in tool.py (read-only connection, SQLite authorizer, time limit).
"""
from __future__ import annotations

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from app.sql.schema import ALLOWED_TABLES, ANCESTORS

MAX_ROWS = 100
DENIED_FUNCTIONS = ("load_extension", "randomblob", "zeroblob")
_HIDDEN_PREFIXES = ("sqlite_", "pragma_", "dbstat", "json_")


class GuardrailError(ValueError):
    """The SQL is not allowed. The message is fed back to the model so it can correct itself."""


def _check_tables(tree: exp.Expression) -> None:
    cte_names = {cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE)}
    if any(name.startswith(_HIDDEN_PREFIXES) for name in cte_names):
        raise GuardrailError("A WITH name may not look like a system table")

    reads_data = False
    for table in tree.find_all(exp.Table):
        if not isinstance(table.this, exp.Identifier):
            raise GuardrailError("Table functions are not allowed")
        if table.args.get("db") or table.args.get("catalog"):
            raise GuardrailError("Schema-qualified table names are not allowed")
        name = table.name.lower()
        if name in ALLOWED_TABLES:
            reads_data = True
        elif name not in cte_names:
            raise GuardrailError(f"Table '{table.name}' is not allowed. Use only: {', '.join(ALLOWED_TABLES)}")
    if not reads_data:
        raise GuardrailError("The query must read from at least one of the database tables")


def _adds_up_rows(func: exp.Expression) -> bool:
    if isinstance(func, exp.Count):
        return not isinstance(func.this, exp.Distinct)  # COUNT(DISTINCT x) ignores repeats
    return isinstance(func, (exp.Sum, exp.Avg)) or func.name.lower() == "total"


def _check_double_counting(tree: exp.Expression) -> None:
    """Refuse a total over joined tables that repeat each other's rows.

    Following foreign keys upwards (holdings -> portfolios -> clients) never repeats a row, so a total is safe
    when one table reaches all the others that way. holdings and transactions both point at portfolios and
    neither reaches the other: joined, every trade is repeated once per holding in its portfolio.
    Not covered: joins to a subquery or WITH table, and joins on the wrong columns.
    """
    for select in tree.find_all(exp.Select):
        funcs = select.find_all(exp.Sum, exp.Avg, exp.Count, exp.Anonymous)
        if not any(f.parent_select is select and _adds_up_rows(f) for f in funcs):
            continue
        start = select.args.get("from_") or select.args.get("from")  # the key's name depends on the sqlglot version
        sources = [s.this for s in (start, *(select.args.get("joins") or [])) if s is not None]
        tables = [s.name.lower() for s in sources if isinstance(s, exp.Table) and s.name.lower() in ANCESTORS]
        # Tables that no other joined table points up to. More than one means they repeat each other's rows.
        ends = [t for t in tables if not any(t in ANCESTORS[other] for other in tables)]
        if len(ends) > 1:
            raise GuardrailError(
                f"The total counts rows more than once, because {' and '.join(ends)} are joined and repeat each "
                "other's rows. Join only the table that holds the value being added up, and remove the other. If the "
                "other is needed as a filter, use WHERE portfolio_id IN (SELECT portfolio_id FROM ...) instead"
            )


def _limit_is_ok(tree: exp.Expression, max_rows: int) -> bool:
    limit = tree.args.get("limit")
    value = limit.expression if isinstance(limit, exp.Limit) else None
    return isinstance(value, exp.Literal) and value.is_int and int(value.this) <= max_rows


def validate_sql(sql: str, max_rows: int = MAX_ROWS) -> str:
    """Return the SQL to execute (normalised, with a row limit), or raise GuardrailError."""
    try:
        statements = [s for s in sqlglot.parse(sql, read="sqlite") if s is not None]
    except SqlglotError as exc:
        raise GuardrailError(f"Could not parse the SQL: {exc}") from exc
    if len(statements) != 1:
        raise GuardrailError("Send exactly one SQL statement")

    tree = statements[0]
    if not isinstance(tree, (exp.Select, exp.SetOperation)):
        raise GuardrailError("Only SELECT queries are allowed")
    if tree.find(exp.Insert, exp.Update, exp.Delete, exp.Drop, exp.Create, exp.Alter, exp.Command, exp.Pragma):
        raise GuardrailError("Only SELECT queries are allowed")
    if any(w.args.get("recursive") for w in tree.find_all(exp.With)):
        raise GuardrailError("Recursive queries are not allowed")
    for func in tree.find_all(exp.Anonymous):
        if func.name.lower() in DENIED_FUNCTIONS:
            raise GuardrailError(f"Function '{func.name}' is not allowed")
    _check_tables(tree)
    _check_double_counting(tree)

    if not _limit_is_ok(tree, max_rows):
        tree = tree.limit(max_rows)
    return tree.sql(dialect="sqlite", comments=False)
