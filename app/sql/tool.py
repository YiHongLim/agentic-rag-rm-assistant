"""SQL tool: question -> one SELECT (written by the LLM) -> guardrails -> read-only execution.

The answer is built from the returned rows only. The LLM writes SQL and never writes the numbers.

Run:  python -m app.sql.tool "Which five clients have the highest AUM?"
"""
from __future__ import annotations

import argparse
import re
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path

from app import llm
from app.sql.guardrails import DENIED_FUNCTIONS, MAX_ROWS, GuardrailError, validate_sql
from app.sql.schema import ALLOWED_TABLES, DEFAULT_SQL_DB, describe_schema

MAX_RETRIES = 2  # CLAUDE.md: self-correct on error, at most 2 retries
TIMEOUT_SECONDS = 5.0
NO_QUERY = "NO_QUERY"
CANNOT_ANSWER = "I cannot answer this from the client database."
NO_ROWS = "No matching records in the client database."

SYSTEM_PROMPT = f"""You write one SQLite SELECT query that answers a relationship manager's question.

{describe_schema()}

Rules:
- Reply with the SQL only: no explanation.
- SELECT only, one statement, only the tables above.
- Give result columns clear names, and include the names (not only ids) of clients or instruments.
- If these tables cannot answer the question (for example it is about regulations, documents, forecasts or
  advice on what to buy), reply exactly {NO_QUERY}."""


@dataclass
class SqlResult:
    question: str
    sql: str | None = None  # the query that was executed, or None if none was
    columns: list[str] = field(default_factory=list)
    rows: list[tuple] = field(default_factory=list)
    error: str | None = None
    attempts: list[dict] = field(default_factory=list)  # one entry per model reply: {"sql", "error"}

    @property
    def ok(self) -> bool:
        return self.sql is not None and self.error is None

    def as_text(self) -> str:
        """Deterministic rendering of the rows. No LLM involved."""
        if not self.ok:
            return CANNOT_ANSWER
        if not self.rows:
            return NO_ROWS
        lines = [" | ".join(self.columns)]
        lines += [" | ".join(_cell(v) for v in row) for row in self.rows]
        if len(self.rows) == MAX_ROWS:
            lines.append(f"(first {MAX_ROWS} rows only)")
        return "\n".join(lines)


def _cell(value: object) -> str:
    if isinstance(value, float):
        return f"{value:,.2f}"
    return "-" if value is None else str(value)


def _authorize(action: int, arg1: str | None, arg2: str | None, db_name: str | None, source: str | None) -> int:
    """SQLite asks this before compiling each operation; everything not listed is denied."""
    if action == sqlite3.SQLITE_SELECT:
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_READ and (arg1 or "").lower() in ALLOWED_TABLES:
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_FUNCTION and (arg2 or "").lower() not in DENIED_FUNCTIONS:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def _require_database(db_path: str | Path) -> Path:
    path = Path(db_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"No database at {path}. Build it with: python -m app.sql.seed")
    return path


def execute(
    sql: str, db_path: str | Path = DEFAULT_SQL_DB, timeout_seconds: float = TIMEOUT_SECONDS
) -> tuple[list[str], list[tuple]]:
    """Run one query on a read-only connection; returns (column names, at most MAX_ROWS rows)."""
    path = _require_database(db_path)
    con = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
    try:
        con.set_authorizer(_authorize)
        deadline = time.monotonic() + timeout_seconds
        con.set_progress_handler(lambda: time.monotonic() > deadline, 10_000)  # true = abort
        cursor = con.execute(sql)
        rows = cursor.fetchmany(MAX_ROWS)
        return [d[0] for d in cursor.description], rows
    finally:
        con.close()


def extract_sql(raw: str) -> str:
    """Strip code fences and chatty preamble. Safety is the guardrails' job, not this function's."""
    fenced = re.search(r"```(?:sql|sqlite)?\s*(.*?)```", raw, re.DOTALL | re.IGNORECASE)
    if fenced:
        return fenced.group(1).strip()
    start = re.search(r"^\s*(?:SELECT|WITH)\b", raw, re.MULTILINE | re.IGNORECASE)
    return (raw[start.start():] if start else raw).strip()


def ask(question: str, db_path: str | Path = DEFAULT_SQL_DB) -> SqlResult:
    """Write SQL, check it, run it; on a guardrail or database error, let the model fix it (cap MAX_RETRIES)."""
    _require_database(db_path)  # fail before spending an LLM call
    result = SqlResult(question=question)
    feedback = ""
    for _ in range(MAX_RETRIES + 1):
        raw = llm.complete(f"Question: {question}{feedback}\n\nSQL:", system=SYSTEM_PROMPT, max_tokens=400)
        if raw.strip().strip("`.\"'").upper() == NO_QUERY:
            result.error = NO_QUERY
            result.attempts.append({"sql": None, "error": NO_QUERY})
            return result
        candidate = extract_sql(raw)
        try:
            safe = validate_sql(candidate)
            result.columns, result.rows = execute(safe, db_path)
        except (GuardrailError, sqlite3.Error) as exc:
            result.error = str(exc)
            result.attempts.append({"sql": candidate, "error": result.error})
            feedback = f"\n\nYour previous query:\n{candidate}\nfailed with: {result.error}\nWrite a corrected query."
            continue
        result.sql, result.error = safe, None
        result.attempts.append({"sql": safe, "error": None})
        return result
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ask the client database a question.")
    parser.add_argument("question")
    args = parser.parse_args()

    result = ask(args.question)
    for attempt in result.attempts:
        if attempt["error"] and attempt["error"] != NO_QUERY:
            print(f"  * rejected: {attempt['sql']!r}: {attempt['error']}")
    if result.sql:
        print(f"SQL:\n  {result.sql}\n")
    print(result.as_text())
