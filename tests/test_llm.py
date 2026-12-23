import json

import httpx
import pytest

from app import llm


@pytest.fixture
def ollama_env(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("LLM_MODEL", "test-model")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://ollama.test")
    monkeypatch.delenv("LLM_API_KEY", raising=False)


def _mock(monkeypatch, handler):
    monkeypatch.setattr(llm, "_transport", httpx.MockTransport(handler))


def test_complete_sends_prompt_and_returns_text(ollama_env, monkeypatch):
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"message": {"role": "assistant", "content": "hello"}, "done": True})

    _mock(monkeypatch, handler)
    assert llm.complete("Hi", system="Be brief") == "hello"
    assert seen["url"] == "http://ollama.test/api/chat"
    assert seen["body"]["model"] == "test-model"
    assert seen["body"]["stream"] is False
    assert seen["body"]["messages"] == [
        {"role": "system", "content": "Be brief"},
        {"role": "user", "content": "Hi"},
    ]


def test_stream_yields_chunks_in_order(ollama_env, monkeypatch):
    lines = [
        {"message": {"content": "Hel"}, "done": False},
        {"message": {"content": "lo"}, "done": False},
        {"message": {"content": ""}, "done": True},
    ]
    body = "\n".join(json.dumps(line) for line in lines).encode()
    _mock(monkeypatch, lambda request: httpx.Response(200, content=body))
    assert list(llm.stream("Hi")) == ["Hel", "lo"]


def test_api_key_sent_as_bearer_when_set(ollama_env, monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "dummy-test-key")
    seen = {}

    def handler(request):
        seen["auth"] = request.headers.get("authorization")
        return httpx.Response(200, json={"message": {"content": "ok"}, "done": True})

    _mock(monkeypatch, handler)
    llm.complete("Hi")
    assert seen["auth"] == "Bearer dummy-test-key"


def test_no_auth_header_without_key(ollama_env, monkeypatch):
    seen = {}

    def handler(request):
        seen["auth"] = request.headers.get("authorization")
        return httpx.Response(200, json={"message": {"content": "ok"}, "done": True})

    _mock(monkeypatch, handler)
    llm.complete("Hi")
    assert seen["auth"] is None


def test_http_error_becomes_llm_error(ollama_env, monkeypatch):
    _mock(monkeypatch, lambda request: httpx.Response(500, text="boom"))
    with pytest.raises(llm.LLMError, match="ollama call failed"):
        llm.complete("Hi")


# ---------- gateway: any OpenAI-compatible endpoint (LiteLLM, Bifrost, Portkey, ...) ----------

@pytest.fixture
def gateway_env(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gateway")
    monkeypatch.setenv("LLM_MODEL", "some-model")
    monkeypatch.setenv("LLM_BASE_URL", "http://gateway.test/v1/")
    monkeypatch.delenv("LLM_API_KEY", raising=False)


def test_gateway_complete_posts_to_chat_completions(gateway_env, monkeypatch):
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "hello"}}]})

    _mock(monkeypatch, handler)
    assert llm.complete("Hi", system="Be brief", temperature=0.2, max_tokens=50) == "hello"
    assert seen["url"] == "http://gateway.test/v1/chat/completions"
    assert seen["body"]["model"] == "some-model"
    assert seen["body"]["stream"] is False
    assert seen["body"]["temperature"] == 0.2 and seen["body"]["max_tokens"] == 50
    assert seen["body"]["messages"] == [
        {"role": "system", "content": "Be brief"},
        {"role": "user", "content": "Hi"},
    ]


def test_gateway_stream_reads_server_sent_events(gateway_env, monkeypatch):
    events = [
        {"choices": [{"delta": {"role": "assistant"}}]},
        {"choices": [{"delta": {"content": "Hel"}}]},
        {"choices": [{"delta": {"content": "lo"}}]},
        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
    ]
    body = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
    _mock(monkeypatch, lambda request: httpx.Response(200, content=body.encode()))
    assert list(llm.stream("Hi")) == ["Hel", "lo"]


def test_gateway_sends_key_as_bearer(gateway_env, monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "dummy-test-key")
    seen = {}

    def handler(request):
        seen["auth"] = request.headers.get("authorization")
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    _mock(monkeypatch, handler)
    llm.complete("Hi")
    assert seen["auth"] == "Bearer dummy-test-key"


def test_gateway_needs_a_base_url(gateway_env, monkeypatch):
    monkeypatch.delenv("LLM_BASE_URL")
    with pytest.raises(llm.LLMError, match="LLM_BASE_URL"):
        llm.complete("Hi")


def test_gateway_http_error_becomes_llm_error(gateway_env, monkeypatch):
    _mock(monkeypatch, lambda request: httpx.Response(429, text="slow down"))
    with pytest.raises(llm.LLMError, match="gateway call failed"):
        llm.complete("Hi")


def test_unknown_provider_raises(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("LLM_MODEL", "x")
    with pytest.raises(llm.LLMError, match="Unknown LLM_PROVIDER"):
        llm.complete("Hi")


def test_missing_model_raises(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.delenv("LLM_MODEL", raising=False)
    with pytest.raises(llm.LLMError, match="LLM_MODEL"):
        list(llm.stream("Hi"))


def test_dispatch_routes_to_selected_provider(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("LLM_MODEL", "g-model")
    monkeypatch.setitem(llm._COMPLETE, "gemini", lambda m, p, *a: f"gemini:{m}:{p}")
    monkeypatch.setitem(llm._STREAM, "gemini", lambda m, p, *a: iter(["a", "b"]))
    assert llm.complete("Hi") == "gemini:g-model:Hi"
    assert list(llm.stream("Hi")) == ["a", "b"]
