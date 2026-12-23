"""The gateway add-on: request log, daily spending limit and rate limit. No LiteLLM needed to run these."""
import asyncio
import importlib.util
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi import HTTPException

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("gateway_hooks", ROOT / "docker" / "gateway_hooks.py")
hooks = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hooks)

NOW = datetime(2026, 12, 23, 10, 0, tzinfo=timezone.utc)


def gateway(tmp_path, budget=1.0, rate=100, now=NOW):
    clock = {"now": now}
    guard = hooks.GatewayGuard(tmp_path, daily_budget=budget, max_per_minute=rate, clock=lambda: clock["now"])
    return guard, clock


def ask(guard):
    return asyncio.run(guard.async_pre_call_hook(None, None, {"model": "rm-openai"}, "completion"))


def finish(guard, cost=0.4, **extra):
    call = {"id": "c1", "model_group": "rm-openai", "model": "gpt-4o-mini", "response_cost": cost,
            "prompt_tokens": 10, "completion_tokens": 5, "messages": "SECRET QUESTION", "response": "SECRET ANSWER", **extra}
    asyncio.run(guard.async_log_success_event({"standard_logging_object": call}, None, NOW, NOW + timedelta(seconds=2)))


def lines(tmp_path):
    return [json.loads(x) for f in sorted(tmp_path.glob("*.jsonl")) for x in f.read_text(encoding="utf-8").splitlines()]


def test_a_finished_call_is_logged_without_the_question_or_the_answer(tmp_path):
    guard, _ = gateway(tmp_path)
    finish(guard)
    (row,) = lines(tmp_path)
    assert (row["status"], row["asked_for"], row["model"], row["cost_usd"]) == ("ok", "rm-openai", "gpt-4o-mini", 0.4)
    assert (row["tokens_in"], row["tokens_out"], row["seconds"]) == (10, 5, 2.0)
    assert "SECRET" not in json.dumps(row)


def test_a_failed_call_is_logged_by_error_type_only(tmp_path):
    guard, _ = gateway(tmp_path)
    kwargs = {"standard_logging_object": {"id": "x", "model": "m"}, "exception": ValueError("Incorrect key sk-abc")}
    asyncio.run(guard.async_log_failure_event(kwargs, None, NOW, NOW))
    (row,) = lines(tmp_path)
    assert row["status"] == "failed" and row["error"] == "ValueError" and "sk-abc" not in json.dumps(row)


def test_calls_are_refused_once_the_daily_limit_is_reached(tmp_path):
    guard, _ = gateway(tmp_path, budget=1.0)
    finish(guard, 0.6)
    ask(guard)
    finish(guard, 0.6)
    with pytest.raises(HTTPException) as err:
        ask(guard)
    assert err.value.status_code == 429 and "spending limit" in err.value.detail
    assert lines(tmp_path)[-1]["status"] == "refused"


def test_the_limit_survives_a_restart_and_clears_the_next_day(tmp_path):
    guard, _ = gateway(tmp_path, budget=1.0)
    finish(guard, 1.5)
    restarted, clock = gateway(tmp_path, budget=1.0)
    with pytest.raises(HTTPException):
        ask(restarted)
    clock["now"] = NOW + timedelta(days=1)
    ask(restarted)


def test_a_damaged_log_line_does_not_stop_the_gateway(tmp_path):
    guard, _ = gateway(tmp_path)
    finish(guard, 1.5)
    with next(tmp_path.glob("*.jsonl")).open("a", encoding="utf-8") as f:
        f.write('{"cost_usd": 0.\n')
    assert gateway(tmp_path)[0].spent_today() == 1.5


def test_too_many_calls_in_a_minute_are_refused_then_allowed_again(tmp_path):
    guard, clock = gateway(tmp_path, rate=2)
    ask(guard), ask(guard)
    with pytest.raises(HTTPException) as err:
        ask(guard)
    assert err.value.status_code == 429
    clock["now"] = NOW + timedelta(seconds=61)
    ask(guard)


def test_the_report_shows_spend_and_backup_use(tmp_path):
    guard, _ = gateway(tmp_path, budget=1.0)
    finish(guard, 0.1)
    finish(guard, 0.2, model_group="rm-backup", model="gpt-4.1-mini")
    text = hooks.report(tmp_path, NOW, budget=1.0)
    assert "0.3000 of 1.00" in text and "gpt-4.1-mini" in text and "gpt-4o-mini" in text


def test_a_refused_call_is_logged_once(tmp_path):
    guard, _ = gateway(tmp_path, rate=0)
    with pytest.raises(HTTPException) as err:
        ask(guard)
    asyncio.run(guard.async_log_failure_event({"exception": err.value}, None, NOW, NOW))  # LiteLLM reports it again
    assert [r["status"] for r in lines(tmp_path)] == ["refused"]
