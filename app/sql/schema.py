"""The synthetic client database: tables, allowed values, and the description given to the LLM."""
from __future__ import annotations

import re
from pathlib import Path

DEFAULT_SQL_DB = Path(__file__).resolve().parents[2] / "data" / "rm.sqlite"
AS_OF = "2026-11-30"  # date of the synthetic snapshot; no transaction is later than this

RISK_PROFILES = ("Conservative", "Balanced", "Growth", "Aggressive")
ASSET_CLASSES = ("Equity Fund", "Bond Fund", "Multi Asset Fund", "Equity", "Bond", "Cash")
MANDATE_TYPES = ("Advisory", "Discretionary", "Execution Only")
SIDES = ("BUY", "SELL")

DDL = """
CREATE TABLE relationship_managers (
    rm_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL
);
CREATE TABLE clients (
    client_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    risk_profile TEXT NOT NULL,
    domicile TEXT NOT NULL,
    onboarding_date TEXT NOT NULL,
    rm_id INTEGER NOT NULL REFERENCES relationship_managers(rm_id)
);
CREATE TABLE portfolios (
    portfolio_id INTEGER PRIMARY KEY,
    client_id INTEGER NOT NULL REFERENCES clients(client_id),
    name TEXT NOT NULL,
    mandate_type TEXT NOT NULL
);
CREATE TABLE instruments (
    instrument_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    asset_class TEXT NOT NULL
);
CREATE TABLE holdings (
    holding_id INTEGER PRIMARY KEY,
    portfolio_id INTEGER NOT NULL REFERENCES portfolios(portfolio_id),
    instrument_id INTEGER NOT NULL REFERENCES instruments(instrument_id),
    market_value_chf REAL NOT NULL
);
CREATE TABLE transactions (
    transaction_id INTEGER PRIMARY KEY,
    portfolio_id INTEGER NOT NULL REFERENCES portfolios(portfolio_id),
    instrument_id INTEGER NOT NULL REFERENCES instruments(instrument_id),
    trade_date TEXT NOT NULL,
    side TEXT NOT NULL,
    amount_chf REAL NOT NULL
);
"""

ALLOWED_TABLES = ("relationship_managers", "clients", "portfolios", "instruments", "holdings", "transactions")


def _ancestors() -> dict[str, frozenset[str]]:
    """For each table, every table reached by following its foreign keys (read from the DDL above)."""
    parents = {
        name: set(re.findall(r"REFERENCES (\w+)", body))
        for name, body in re.findall(r"CREATE TABLE (\w+) \((.*?)\n\);", DDL, re.DOTALL)
    }

    def climb(table: str) -> set[str]:
        return parents[table].union(*(climb(p) for p in parents[table]))

    return {table: frozenset(climb(table)) for table in parents}


ANCESTORS = _ancestors()


def _listed(values: tuple[str, ...]) -> str:
    return ", ".join(f"'{v}'" for v in values)


def describe_schema() -> str:
    """Tables plus the facts a model cannot guess from column names."""
    return f"""{DDL.strip()}

Allowed values:
- clients.risk_profile: {_listed(RISK_PROFILES)}
- portfolios.mandate_type: {_listed(MANDATE_TYPES)}
- instruments.asset_class: {_listed(ASSET_CLASSES)}
- transactions.side: {_listed(SIDES)}

Notes:
- All money amounts are in CHF. Dates are text 'YYYY-MM-DD'. The data is a snapshot as of {AS_OF}.
- A client's assets under management (AUM) = SUM(holdings.market_value_chf) over all of the client's portfolios.
- "Fund" means only instruments whose asset_class ends in 'Fund' (asset_class LIKE '%Fund'); shares, bonds and cash are
  not funds. "Holding" or "instrument" means any of them.
- Match names with LIKE, e.g. instruments.name LIKE '%KAF Bond%' or clients.name LIKE '%Birch%'."""
