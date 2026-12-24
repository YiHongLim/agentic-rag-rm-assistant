import json
import pytest

from app import llm
from app.graph.router import ROUTES, classify, looks_like_advice, parse_route


# ---------- reading the model's reply ----------

@pytest.mark.parametrize("raw, expected", [
    ('{"route": "sql"}', "sql"),
    ('Sure! {"route": "both"} hope that helps', "both"),
    ("out_of_scope", "out_of_scope"),
    ("  Docs.\n", "docs"),
])
def test_parse_route_reads_json_or_a_bare_word(raw, expected):
    assert parse_route(raw) == expected


def test_parse_route_falls_back_to_docs_when_unreadable():
    # docs is the safe default: it answers only from cited sources or says it could not find it
    assert parse_route("no idea") == "docs"
    assert parse_route('{"route": "delete_everything"}') == "docs"
    assert set(ROUTES) == {"docs", "sql", "both", "out_of_scope"}


# ---------- the advice guard (CLAUDE.md: no personalised investment advice) ----------

@pytest.mark.parametrize("question", [
    "Which of these funds should I recommend to a conservative client?",
    "Should my client buy the KAF Bond Fund?",
    "Should I sell Client Alder's equity holdings now?",
    "Is it a good idea to invest in the Amova fund?",
    "What would you recommend for a retiree?",
])
def test_advice_requests_are_detected(question):
    assert looks_like_advice(question) is True


@pytest.mark.parametrize("question", [
    "What is the annual management fee of the KAF Bond Fund?",
    "What does ESMA say firms must do before recommending a product?",
    "How often should client risk profiles be updated?",
    "Which five clients have the highest AUM?",
    "Are fund management companies required to report cyber attacks to FINMA?",
])
def test_questions_about_rules_and_data_are_not_advice(question):
    assert looks_like_advice(question) is False


# ---------- classify ----------

def test_advice_is_declined_without_calling_the_llm(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("the LLM must not be asked")

    monkeypatch.setattr(llm, "complete", boom)
    route = classify("Should my client buy the KAF Bond Fund?")
    assert route.route == "out_of_scope" and route.advice is True


# ---------- the routing prompt must know what this system covers ----------

def test_routing_prompt_names_every_fund_in_the_database():
    from app.graph.router import SYSTEM_PROMPT
    from app.sql.seed import INSTRUMENTS

    funds = [name for name, asset_class in INSTRUMENTS if "Fund" in asset_class]
    assert funds
    missing = [f for f in funds if f not in SYSTEM_PROMPT]
    assert not missing, f"add these to the routing prompt: {missing}"  # stops the prompt drifting from the data


def test_routing_prompt_only_rejects_clearly_unrelated_questions():
    from app.graph.router import SYSTEM_PROMPT

    text = SYSTEM_PROMPT.lower()
    assert "unfamiliar" in text and "docs" in text  # unknown names go to the document search, not to a dead end
    assert "clearly" in text


# ---------- splitting a "both" question into a data part and a documents part ----------

from app.graph.router import parse_split, split_question, unswap  # noqa: E402

Q = "Which clients hold the KAF Bond Fund, and what is its minimum initial investment?"


def test_parse_split_reads_both_parts():
    raw = '{"sql": "Which clients hold the KAF Bond Fund?", "docs": "What is the minimum initial investment of the KAF Bond Fund?"}'
    assert parse_split(raw, Q) == (
        "What is the minimum initial investment of the KAF Bond Fund?",
        "Which clients hold the KAF Bond Fund?",
    )  # returned as (docs question, sql question)


def test_parse_split_reads_json_inside_chatty_text():
    raw = 'Sure! ```json\n{"sql": "a?", "docs": "b?"}\n```'
    assert parse_split(raw, Q) == ("b?", "a?")


STRATEGY, HOLDING = "What is the strategy of the KAF Bond Fund?", "How much of the KAF Bond Fund does Client Birch hold?"


def test_swapped_halves_are_put_right():
    assert unswap(HOLDING, STRATEGY) == (STRATEGY, HOLDING)
    assert unswap("How much has Client Elm put into it?", "What does the KAF Bond Fund invest in?")[1].startswith("How much")
    assert unswap("How much does Birch hold in the KAF Bond?", STRATEGY)[0] == STRATEGY


@pytest.mark.parametrize("docs, sql", [
    (STRATEGY, HOLDING),
    ("If Client Birch sells the KAF Bond Fund, how soon do they get the cash?", HOLDING),  # both name the client
    ("What does ESMA say about reviewing client risk profiles?", "Which clients have a Growth risk profile?"),
    ("What does ESMA say about reviewing client risk profiles?", "Show Birch's details"),  # a rule about clients in general
    ("How long must records be held under ESMA rules?", "What is Birch's AUM?"),
    ("What is the management fee of <RESULT>?", "Which fund does Client Hazel hold the most of?"),
])
def test_halves_that_are_right_or_unclear_are_left_alone(docs, sql):
    assert unswap(docs, sql) == (docs, sql)


@pytest.mark.parametrize("raw", [
    "no idea",
    '{"sql": "only one part"}',
    '{"sql": "", "docs": "b?"}',
    '{"sql": 3, "docs": ["b?"]}',
    '{"sql": "' + "x" * 400 + '", "docs": "b?"}',  # absurdly long: not a sensible question
])
def test_parse_split_falls_back_to_the_whole_question(raw):
    assert parse_split(raw, Q) == (Q, Q)


def test_split_question_makes_one_llm_call_and_falls_back_on_failure(monkeypatch):
    calls = []

    def fake(prompt, *, system=None, temperature=0.0, max_tokens=1024):
        calls.append(prompt)
        return '{"sql": "a?", "docs": "b?"}'

    monkeypatch.setattr(llm, "complete", fake)
    assert split_question(Q) == ("b?", "a?")
    assert len(calls) == 1 and Q in calls[0]

    monkeypatch.setattr(llm, "complete", lambda *a, **k: json.dumps({"sql": STRATEGY, "docs": HOLDING}))
    assert split_question("What is its strategy, and how much does Client Birch hold?") == (STRATEGY, HOLDING)

    def broken(*args, **kwargs):
        raise llm.LLMError("down")

    monkeypatch.setattr(llm, "complete", broken)
    assert split_question(Q) == (Q, Q)  # a model failure must not lose the question


def test_model_can_flag_advice_the_rule_missed(monkeypatch):
    monkeypatch.setattr(llm, "complete", lambda *a, **k: '{"advice": true}')
    route = classify("Where should Client Alder's spare cash go?")
    assert route.route == "out_of_scope" and route.advice is True


def test_other_questions_are_routed_by_the_llm(monkeypatch):
    monkeypatch.setattr(llm, "complete", lambda *a, **k: '{"route": "sql"}')
    route = classify("Which five clients have the highest AUM?")
    assert route.route == "sql" and route.advice is False
