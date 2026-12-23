"""Add-on for the LiteLLM gateway: a request log, a daily spending limit and a rate limit.

LiteLLM loads `handler` (see `callbacks` in litellm_config.yaml). Its own budgets need a Postgres database; this keeps
one log file per day instead and adds up the cost from it, so the limit still holds after a restart.

The log says who was asked, which model answered, tokens, cost and time. It never holds the question, the answer or an
error message, because those can contain client data or part of a key.

Settings (environment): GATEWAY_LOG_DIR, GATEWAY_DAILY_BUDGET_USD, GATEWAY_MAX_CALLS_PER_MINUTE.
Today's report:         python docker/gateway_hooks.py
"""
from __future__ import annotations

import json
import os
import threading
from collections import Counter, deque
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path

from fastapi import HTTPException

try:
    from litellm.integrations.custom_logger import CustomLogger
except ImportError:  # the tests and the report run without LiteLLM
    CustomLogger = object

LOG_DIR = Path(os.getenv("GATEWAY_LOG_DIR") or Path.home() / "litellm" / "logs")
DAILY_BUDGET_USD = float(os.getenv("GATEWAY_DAILY_BUDGET_USD") or 1.0)
MAX_CALLS_PER_MINUTE = int(os.getenv("GATEWAY_MAX_CALLS_PER_MINUTE") or 300)

REFUSED = "Gateway: "


def _now() -> datetime:
    return datetime.now().astimezone()


def _log_file(log_dir: Path, day: datetime) -> Path:
    return log_dir / f"requests-{day:%Y-%m-%d}.jsonl"


def read_log(log_dir: Path, day: datetime) -> list[dict]:
    path = _log_file(log_dir, day)
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines() if path.exists() else []:
        try:
            rows.append(json.loads(line))
        except ValueError:  # a line cut short by a crash
            continue
    return rows


class GatewayGuard(CustomLogger):
    def __init__(self, log_dir: Path, daily_budget: float, max_per_minute: int, clock: Callable[[], datetime] = _now):
        super().__init__()
        self.log_dir, self.daily_budget, self.max_per_minute, self.clock = log_dir, daily_budget, max_per_minute, clock
        self._lock = threading.Lock()
        self._recent: deque[datetime] = deque()
        log_dir.mkdir(parents=True, exist_ok=True)
        _log_file(log_dir, clock()).touch()  # fail at start-up, not later, if the log cannot be written
        self._load_day()

    def _load_day(self) -> None:
        now = self.clock()
        self._day = now.date()
        self._spent = sum(r.get("cost_usd") or 0 for r in read_log(self.log_dir, now))

    def spent_today(self) -> float:
        if self.clock().date() != self._day:
            self._load_day()
        return self._spent

    def _write(self, row: dict) -> None:
        with self._lock:
            self.spent_today()  # moves on to a new day if needed
            now = self.clock()
            with _log_file(self.log_dir, now).open("a", encoding="utf-8") as f:
                f.write(json.dumps({"time": now.isoformat(timespec="seconds"), **row}) + "\n")
            self._spent += row.get("cost_usd") or 0

    # ---------- before a call: may it go ahead? ----------

    async def async_pre_call_hook(self, user_api_key_dict, cache, data: dict, call_type):
        now = self.clock()
        with self._lock:
            while self._recent and now - self._recent[0] >= timedelta(minutes=1):
                self._recent.popleft()
            reason = None
            if self.spent_today() >= self.daily_budget:
                reason = "daily spending limit reached"
            elif len(self._recent) >= self.max_per_minute:
                reason = "too many calls in one minute"
            else:
                self._recent.append(now)
        if reason:
            self._write({"status": "refused", "asked_for": data.get("model"), "error": reason})
            raise HTTPException(status_code=429, detail=f"{REFUSED}{reason}.")
        return data

    # ---------- after a call: write it down ----------

    @staticmethod
    def _row(kwargs: dict, start: datetime, end: datetime) -> dict:
        call = kwargs.get("standard_logging_object") or {}
        return {"id": call.get("id"), "asked_for": call.get("model_group"), "model": call.get("model"),
                "tokens_in": call.get("prompt_tokens"), "tokens_out": call.get("completion_tokens"),
                "cost_usd": call.get("response_cost") or 0, "seconds": round((end - start).total_seconds(), 2)}

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        self._write({"status": "ok", **self._row(kwargs, start_time, end_time)})

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
        exception = kwargs.get("exception")
        if isinstance(exception, HTTPException) and str(exception.detail).startswith(REFUSED):
            return  # our own refusal, already written down before the call
        error = type(exception).__name__
        self._write({"status": "failed", **self._row(kwargs, start_time, end_time), "error": error})


def report(log_dir: Path, day: datetime, budget: float) -> str:
    rows = read_log(log_dir, day)
    out = [f"Gateway report for {day:%Y-%m-%d}",
           f"Spent (USD, estimated): {sum(r.get('cost_usd') or 0 for r in rows):.4f} of {budget:.2f}",
           "Calls: " + (", ".join(f"{n} {s}" for s, n in Counter(r["status"] for r in rows).items()) or "none")]
    for model, n in Counter(r["model"] for r in rows if r["status"] == "ok").items():
        mine = [r for r in rows if r["status"] == "ok" and r["model"] == model]
        out.append(f"  {model}: {n} calls, {sum(r.get('cost_usd') or 0 for r in mine):.4f} USD, "
                   f"{sum(r['seconds'] for r in mine) / n:.1f}s on average")
    return "\n".join(out)


if __name__ == "__main__":
    print(report(LOG_DIR, _now(), DAILY_BUDGET_USD))
elif CustomLogger is not object:  # loaded by the gateway
    handler = GatewayGuard(LOG_DIR, DAILY_BUDGET_USD, MAX_CALLS_PER_MINUTE)
