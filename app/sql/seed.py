"""Build the synthetic client database. Deterministic: the same code always gives the same rows.

Every client, relationship manager, position and trade is invented. The four funds reuse the names of the
public factsheets in data/pdfs/ so that later questions can combine documents and data; their values here
are invented too.

Run:  python -m app.sql.seed
"""
from __future__ import annotations

import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path

from app.sql.schema import AS_OF, DDL, DEFAULT_SQL_DB, MANDATE_TYPES, RISK_PROFILES

SEED = 42

MANAGERS = ["Mara Testwell", "Jon Sample", "Priya Placeholder"]
CLIENTS = [
    "Alder", "Birch", "Cedar", "Dahlia", "Elm", "Fennel", "Ginkgo", "Hazel", "Iris", "Juniper",
    "Kestrel", "Larch", "Maple", "Nettle", "Orchid", "Poplar", "Quince", "Rowan", "Sorrel", "Tamarind",
]
DOMICILES = ["Switzerland", "Singapore", "Malaysia", "Germany", "United Kingdom"]
INSTRUMENTS = [
    ("KAF Bond Fund", "Bond Fund"),
    ("Amova Singapore Dividend Equity Fund", "Equity Fund"),
    ("Principal Global Multi Asset Income Fund", "Multi Asset Fund"),
    ("Eastspring Investments Global Equity Fund", "Equity Fund"),
    ("Sample Alpine Industrials AG", "Equity"),
    ("Sample Harbour Bank Ltd", "Equity"),
    ("Sample Meridian Health Inc", "Equity"),
    ("Sample Confederation 1.5% 2031", "Bond"),
    ("Sample Utilities 3.0% 2029", "Bond"),
    ("CHF Cash", "Cash"),
]


def _day(rng: random.Random, start: date, end: date) -> str:
    return (start + timedelta(days=rng.randint(0, (end - start).days))).isoformat()


def _rows(rng: random.Random) -> dict[str, list[tuple]]:
    end = date.fromisoformat(AS_OF)
    clients, portfolios, holdings, transactions = [], [], [], []
    for client_id, name in enumerate(CLIENTS, start=1):
        clients.append((
            client_id, f"Client {name}", rng.choice(RISK_PROFILES), rng.choice(DOMICILES),
            _day(rng, date(2018, 1, 1), date(2026, 6, 30)), rng.randint(1, len(MANAGERS)),
        ))
        for n in range(1, rng.randint(1, 2) + 1):
            portfolio_id = len(portfolios) + 1
            portfolios.append((portfolio_id, client_id, f"{name} Portfolio {n}", rng.choice(MANDATE_TYPES)))
            for instrument_id in rng.sample(range(1, len(INSTRUMENTS) + 1), rng.randint(3, 6)):
                value = float(rng.randint(20, 900) * 1000)
                holdings.append((len(holdings) + 1, portfolio_id, instrument_id, value))
                for _ in range(rng.randint(1, 2)):
                    transactions.append((
                        len(transactions) + 1, portfolio_id, instrument_id,
                        _day(rng, date(2025, 1, 1), end), "BUY" if rng.random() < 0.75 else "SELL",
                        float(rng.randint(5, 200) * 1000),
                    ))
    return {
        "relationship_managers": list(enumerate(MANAGERS, start=1)),
        "clients": clients,
        "portfolios": portfolios,
        "instruments": [(i, name, cls) for i, (name, cls) in enumerate(INSTRUMENTS, start=1)],
        "holdings": holdings,
        "transactions": transactions,
    }


def build_database(path: str | Path = DEFAULT_SQL_DB) -> Path:
    """Create (or recreate) the database at `path` and return it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    con = sqlite3.connect(path)
    try:
        con.executescript(DDL)
        for table, rows in _rows(random.Random(SEED)).items():
            marks = ", ".join("?" * len(rows[0]))
            con.executemany(f"INSERT INTO {table} VALUES ({marks})", rows)
        con.commit()
    finally:
        con.close()
    return path


if __name__ == "__main__":
    print(f"Built {build_database()}")
