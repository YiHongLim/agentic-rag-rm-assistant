"""When the gateway refuses a call because of a limit, the user is told so (not "check the gateway is running")."""
import httpx
import pytest

from app import llm
from app.api.main import _public_message


@pytest.fixture
def gateway(monkeypatch):
    def answer(status):
        monkeypatch.setenv("LLM_PROVIDER", "gateway")
        monkeypatch.setenv("LLM_MODEL", "rm-openai")
        monkeypatch.setenv("LLM_BASE_URL", "http://gateway/v1")
        monkeypatch.setattr(llm, "_transport", httpx.MockTransport(lambda request: httpx.Response(status, json={})))
    return answer


@pytest.mark.parametrize("call", [lambda: llm.complete("q"), lambda: list(llm.stream("q"))])
def test_a_429_becomes_a_limit_error_and_other_failures_do_not(gateway, call):
    gateway(429)
    with pytest.raises(llm.LLMLimitError) as err:
        call()
    assert "usage limit" in _public_message(err.value)
    gateway(500)
    with pytest.raises(llm.LLMError) as err:
        call()
    assert not isinstance(err.value, llm.LLMLimitError) and "could not be reached" in _public_message(err.value)


def test_a_stopped_gateway_is_noticed_quickly_but_slow_answers_are_allowed():
    """In WSL with shared networking a closed port hangs instead of refusing, so connecting needs its own short limit."""
    with llm._ollama_client() as client:
        assert client.timeout.connect <= 5
        assert client.timeout.read == llm.TIMEOUT_SECONDS
