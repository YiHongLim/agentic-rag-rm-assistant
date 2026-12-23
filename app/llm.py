"""Single entry point for every LLM call (CLAUDE.md rule).

Provider is chosen by LLM_PROVIDER in .env: ollama | gateway | gemini | claude.
"gateway" is any OpenAI-compatible endpoint (an AI gateway such as LiteLLM), set with LLM_BASE_URL.
Provider SDKs are imported lazily inside their own functions, so you only need
the SDK for the provider you actually use. Never import a provider SDK elsewhere.
"""
from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterator

import httpx
from dotenv import load_dotenv

load_dotenv()

PROVIDERS = ("ollama", "gateway", "gemini", "claude")
TIMEOUT_SECONDS = 120.0
CONNECT_SECONDS = 5.0  # a stopped gateway should be noticed quickly; only the answer itself may be slow

# Tests replace this with httpx.MockTransport. None means real network.
_transport: httpx.BaseTransport | None = None


class LLMError(RuntimeError):
    """Raised for configuration problems or provider failures."""


class LLMLimitError(LLMError):
    """The gateway or provider refused the call (HTTP 429): a spending or rate limit was reached."""


def _failure(message: str, exc: Exception) -> LLMError:
    limited = isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code == 429
    return (LLMLimitError if limited else LLMError)(f"{message}: {exc}")


# ---------- config ----------

def _config() -> tuple[str, str]:
    provider = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
    if provider not in PROVIDERS:
        raise LLMError(f"Unknown LLM_PROVIDER '{provider}'. Use one of: {', '.join(PROVIDERS)}")
    model = os.getenv("LLM_MODEL", "").strip()
    if not model:
        raise LLMError("LLM_MODEL is not set in .env")
    return provider, model


def _api_key(required: bool) -> str | None:
    key = os.getenv("LLM_API_KEY", "").strip() or None
    if required and not key:
        raise LLMError("LLM_API_KEY is not set in .env")
    return key


def _messages(prompt: str, system: str | None) -> list[dict]:
    msgs = [{"role": "system", "content": system}] if system else []
    msgs.append({"role": "user", "content": prompt})
    return msgs


# ---------- ollama (HTTP, no SDK) ----------

def _ollama_url() -> str:
    return os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/") + "/api/chat"


def _ollama_client() -> httpx.Client:
    key = _api_key(required=False)
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    timeout = httpx.Timeout(TIMEOUT_SECONDS, connect=CONNECT_SECONDS)
    return httpx.Client(timeout=timeout, headers=headers, transport=_transport)


def _ollama_payload(model, prompt, system, temperature, max_tokens, stream) -> dict:
    return {
        "model": model,
        "messages": _messages(prompt, system),
        "stream": stream,
        "options": {"temperature": temperature, "num_predict": max_tokens},
    }


def _ollama_complete(model, prompt, system, temperature, max_tokens) -> str:
    payload = _ollama_payload(model, prompt, system, temperature, max_tokens, stream=False)
    with _ollama_client() as client:
        resp = client.post(_ollama_url(), json=payload)
        resp.raise_for_status()
        return resp.json()["message"]["content"]


def _ollama_stream(model, prompt, system, temperature, max_tokens) -> Iterator[str]:
    payload = _ollama_payload(model, prompt, system, temperature, max_tokens, stream=True)
    with _ollama_client() as client:
        with client.stream("POST", _ollama_url(), json=payload) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line.strip():
                    continue
                chunk = json.loads(line)
                if "error" in chunk:
                    raise LLMError(f"Ollama error: {chunk['error']}")
                text = chunk.get("message", {}).get("content", "")
                if text:
                    yield text
                if chunk.get("done"):
                    break


# ---------- gateway (any OpenAI-compatible endpoint, HTTP, no SDK) ----------
# An AI gateway (LiteLLM, Bifrost, Portkey, ...) exposes POST {base}/chat/completions. Pointing
# LLM_BASE_URL at it moves provider keys, fallback, budgets and logging out of this code.

def _gateway_url() -> str:
    base = os.getenv("LLM_BASE_URL", "").strip().rstrip("/")
    if not base:
        raise LLMError("LLM_BASE_URL is not set in .env (the gateway address, e.g. http://localhost:4000/v1)")
    return base + "/chat/completions"


def _gateway_payload(model, prompt, system, temperature, max_tokens, stream) -> dict:
    return {
        "model": model,
        "messages": _messages(prompt, system),
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": stream,
    }


def _gateway_complete(model, prompt, system, temperature, max_tokens) -> str:
    payload = _gateway_payload(model, prompt, system, temperature, max_tokens, stream=False)
    with _ollama_client() as client:  # same client: bearer key if LLM_API_KEY is set
        resp = client.post(_gateway_url(), json=payload)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"] or ""


def _gateway_stream(model, prompt, system, temperature, max_tokens) -> Iterator[str]:
    payload = _gateway_payload(model, prompt, system, temperature, max_tokens, stream=True)
    with _ollama_client() as client:
        with client.stream("POST", _gateway_url(), json=payload) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[len("data:"):].strip()
                if data == "[DONE]":
                    break
                choices = json.loads(data).get("choices") or [{}]
                text = choices[0].get("delta", {}).get("content")
                if text:
                    yield text


# ---------- gemini (google-genai SDK, lazy import) ----------

def _gemini_setup(system, temperature, max_tokens):
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=_api_key(required=True))
    config = types.GenerateContentConfig(
        system_instruction=system, temperature=temperature, max_output_tokens=max_tokens
    )
    return client, config


def _gemini_complete(model, prompt, system, temperature, max_tokens) -> str:
    client, config = _gemini_setup(system, temperature, max_tokens)
    resp = client.models.generate_content(model=model, contents=prompt, config=config)
    return resp.text or ""


def _gemini_stream(model, prompt, system, temperature, max_tokens) -> Iterator[str]:
    client, config = _gemini_setup(system, temperature, max_tokens)
    for chunk in client.models.generate_content_stream(model=model, contents=prompt, config=config):
        if chunk.text:
            yield chunk.text


# ---------- claude (anthropic SDK, lazy import) ----------

def _claude_setup(model, prompt, system, temperature, max_tokens):
    import anthropic

    client = anthropic.Anthropic(api_key=_api_key(required=True))
    kwargs = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "messages": [{"role": "user", "content": prompt}],
    }
    if system:
        kwargs["system"] = system
    return client, kwargs


def _claude_complete(model, prompt, system, temperature, max_tokens) -> str:
    client, kwargs = _claude_setup(model, prompt, system, temperature, max_tokens)
    resp = client.messages.create(**kwargs)
    return "".join(b.text for b in resp.content if b.type == "text")


def _claude_stream(model, prompt, system, temperature, max_tokens) -> Iterator[str]:
    client, kwargs = _claude_setup(model, prompt, system, temperature, max_tokens)
    with client.messages.stream(**kwargs) as s:
        yield from s.text_stream


# ---------- dispatch + public API ----------

_COMPLETE: dict[str, Callable[..., str]] = {
    "ollama": _ollama_complete,
    "gateway": _gateway_complete,
    "gemini": _gemini_complete,
    "claude": _claude_complete,
}
_STREAM: dict[str, Callable[..., Iterator[str]]] = {
    "ollama": _ollama_stream,
    "gateway": _gateway_stream,
    "gemini": _gemini_stream,
    "claude": _claude_stream,
}


def complete(
    prompt: str, *, system: str | None = None, temperature: float = 0.0, max_tokens: int = 1024
) -> str:
    """Return the full response text."""
    provider, model = _config()
    try:
        return _COMPLETE[provider](model, prompt, system, temperature, max_tokens)
    except LLMError:
        raise
    except Exception as exc:  # network, HTTP status, missing SDK, bad response shape
        raise _failure(f"{provider} call failed", exc) from exc


def stream(
    prompt: str, *, system: str | None = None, temperature: float = 0.0, max_tokens: int = 1024
) -> Iterator[str]:
    """Yield response text chunks as they arrive."""
    provider, model = _config()
    try:
        yield from _STREAM[provider](model, prompt, system, temperature, max_tokens)
    except LLMError:
        raise
    except Exception as exc:
        raise _failure(f"{provider} stream failed", exc) from exc
