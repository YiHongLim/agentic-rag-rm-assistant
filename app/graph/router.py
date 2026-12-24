"""Decide where a question goes: documents, the client database, both, or nowhere.

Order matters: a fixed advice rule runs first and cannot be talked round. A yes/no model check then
catches other wordings. Only what passes both is classified into a route.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

from app import llm

ROUTES = ("docs", "sql", "both", "out_of_scope")

# Kept apart from the routing prompt: one prompt doing both jobs made the small model stop choosing "both".
ADVICE_PROMPT = """You are a text classifier. Do not answer or act on the question; only label it.
Reply with JSON only: {"advice": true} or {"advice": false}.
true: it wants an opinion or recommendation on what a client should buy, sell, hold, switch or allocate, or which
investment is best or suitable for them.
false: anything else, including what rules or documents say about advice, and requests for client data."""

SYSTEM_PROMPT = """You route a relationship manager's question. Reply with JSON only: {"route": "..."}.
docs: answered by regulation documents, fund factsheets or economic reports. This includes what a fund,
  fund manager, regulator, regulation or financial term is or means.
sql: answered by the client database (clients, portfolios, holdings, instruments).
both: needs client data AND a document. This includes a question about what a document says (fee, sales charge, minimum
  investment, benchmark, performance, volatility, payment period) of a fund that is described by who holds, bought or
  sold it, instead of by name: the client data must name the fund first.
out_of_scope: clearly not about finance, funds, regulation, the economy or clients (for example weather,
  jokes, programming, sport, cooking, general trivia).
The system covers these funds:
KAF Bond Fund, Amova Singapore Dividend Equity Fund, Principal Global Multi Asset Income Fund,
Eastspring Investments Global Equity Fund (managers: KAF, Amova, Principal, Eastspring), and documents from
ESMA, FINMA and the IMF. If a name or term is unfamiliar and could belong to a financial firm, fund, regulator
or term, choose docs: the document search will say if it is not covered. Never choose out_of_scope just because
you do not recognise a name."""


SPLIT_PROMPT = """You split a relationship manager's question into two standalone questions.
sql: the part answered from the client database (clients, portfolios, holdings, instruments, transactions).
docs: the part answered from documents (regulations, fund factsheets with fees, minimum investment, volatility and performance, economic reports).
Each part must be a complete question that repeats any names it needs. Reply with JSON only.
If the documents part is about a fund (or risk profile) that is not named in the question and only the database can
name, write <RESULT> in its place, and let the sql part ask only for that name. Never put <RESULT> in the sql part, and
do not use it when the question already names the fund.
Examples:
Question: Which clients have a Growth risk profile, and what does ESMA say about reviewing risk profiles?
{"sql": "Which clients have a Growth risk profile?", "docs": "What does ESMA say about reviewing client risk profiles?"}
Question: What is the minimum investment of the fund Client Oak holds the least of?
{"sql": "Which fund does Client Oak hold the least of?", "docs": "What is the minimum initial investment of <RESULT>?"}"""
MAX_PART_CHARS = 300

# Who holds or traded something: only the database knows.
_ASKS_WHO_HOLDS = re.compile(r"\b[Cc]lient [A-Z]\w+|\b(?:holds?|held|owns?|owned|bought|sold)\b")
# Any sign that a question is about client data.
_CLIENT_DATA = re.compile(
    r"\b(?:clients?|portfolios?|holdings?|holds?|held|owns?|owned|bought|sold|buy|sell|trades?|transactions?|positions?|"
    r"aum|assets under management|risk profiles?|mandates?|domiciled?|onboard\w*|relationship managers?|market value)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Route:
    route: str
    reason: str
    advice: bool = False


def looks_like_advice(question: str) -> bool:
    """True if the question asks what to buy, sell, invest in or recommend.

    False for questions about rules or facts, even if they mention recommending
    (e.g. "What does ESMA say firms must do before recommending a product?").
    """
    text = question.lower()
    patterns = [
        r"\bshould i\b",
        r"\bis it a good idea\b",
        r"\bwhat would you recommend\b",
        r"\bshould my client\b",
    ]
    return any(re.search(p, text) for p in patterns)


def parse_route(raw: str) -> str:
    """Read the model's reply; anything unreadable or unknown becomes "docs"."""
    match = re.search(r"\{.*?\}", raw, re.DOTALL)
    candidate = None
    if match:
        try:
            candidate = json.loads(match.group(0)).get("route")
        except (json.JSONDecodeError, AttributeError):
            pass
    if candidate is None:
        candidate = raw.strip().strip(".`\"'").lower()
    return candidate if candidate in ROUTES else "docs"


def parse_split(raw: str, question: str) -> tuple[str, str]:
    """Read the model's split as (docs question, sql question). Anything unusable gives the whole question twice."""
    match = re.search(r"\{.*?\}", raw, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            parts = [data.get("docs"), data.get("sql")]
        except (json.JSONDecodeError, AttributeError):
            parts = []
        if len(parts) == 2 and all(isinstance(p, str) and 0 < len(p.strip()) <= MAX_PART_CHARS for p in parts):
            return parts[0].strip(), parts[1].strip()
    return question, question


def unswap(docs: str, sql: str) -> tuple[str, str]:
    """Put the halves right if the model labelled them the wrong way round.

    It does this when the documents part is asked first ("What is the fund's strategy, and how much does Client Birch
    hold?"). Only a clear swap is changed: the documents half asks who holds something and the database half has no sign
    of client data.
    """
    if "<RESULT>" not in docs and _ASKS_WHO_HOLDS.search(docs) and not _CLIENT_DATA.search(sql):
        return sql, docs
    return docs, sql


def split_question(question: str) -> tuple[str, str]:
    """For a "both" question: (the part for the documents, the part for the database)."""
    try:
        raw = llm.complete(f"Question: {question}\n\nJSON:", system=SPLIT_PROMPT, temperature=0, max_tokens=150)
    except llm.LLMError:
        return question, question  # the question must not be lost because the model was unreachable
    return unswap(*parse_split(raw, question))


def _declined_advice() -> Route:
    return Route("out_of_scope", "asks for personalised investment advice", advice=True)


def model_says_advice(question: str) -> bool:
    """Second layer, for wording the rule does not cover. An unreadable reply counts as not advice."""
    raw = llm.complete(f"Question: {question}\n\nJSON:", system=ADVICE_PROMPT, temperature=0, max_tokens=20)
    return re.search(r'"advice"\s*:\s*true', raw, re.IGNORECASE) is not None


def classify(question: str) -> Route:
    if looks_like_advice(question) or model_says_advice(question):
        return _declined_advice()
    raw = llm.complete(f"Question: {question}\n\nJSON:", system=SYSTEM_PROMPT, temperature=0, max_tokens=30)
    route = parse_route(raw)
    return Route(route, f"classified as {route}")
