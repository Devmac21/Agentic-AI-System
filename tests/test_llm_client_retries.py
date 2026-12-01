"""Retries for transient LLM HTTP failures (429 / 503)."""

from __future__ import annotations

import httpx
import pytest

from backend.llm_client import LLMClient, LLMRateLimitError


class _FakeSettings:
    openai_api_key = "test-key"
    openai_base_url = "https://api.example.com/v1"
    chat_model = "test-model"
    llm_stub_mode = False

    def effective_stub_mode(self) -> bool:
        return False


@pytest.mark.asyncio
async def test_complete_retries_429_then_succeeds(monkeypatch: pytest.MonkeyPatch) -> None:
    client = LLMClient()
    client._settings = _FakeSettings()  # type: ignore[assignment]
    monkeypatch.setattr("backend.llm_client.asyncio.sleep", _noop_sleep)

    calls = {"n": 0}

    async def fake_post(url, headers=None, json=None):  # noqa: ANN001
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(429, json={"error": {"message": "rate"}}, request=httpx.Request("POST", url))
        return httpx.Response(
            200,
            json={
                "model": "test-model",
                "choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            },
            request=httpx.Request("POST", url),
        )

    http = httpx.AsyncClient()
    monkeypatch.setattr(http, "post", fake_post)

    async def get_http() -> httpx.AsyncClient:
        return http

    monkeypatch.setattr(client, "_get_http", get_http)

    text, meta = await client.complete([{"role": "user", "content": "hi"}])
    assert text == "ok"
    assert calls["n"] == 3
    assert meta["model"] == "test-model"
    await http.aclose()


@pytest.mark.asyncio
async def test_complete_raises_clear_message_after_exhausted_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = LLMClient()
    client._settings = _FakeSettings()  # type: ignore[assignment]
    monkeypatch.setattr("backend.llm_client.asyncio.sleep", _noop_sleep)

    async def always_429(url, headers=None, json=None):  # noqa: ANN001
        return httpx.Response(
            429,
            text='{"error":{"message":"Too Many Requests"}}',
            request=httpx.Request("POST", url),
        )

    http = httpx.AsyncClient()
    monkeypatch.setattr(http, "post", always_429)

    async def get_http() -> httpx.AsyncClient:
        return http

    monkeypatch.setattr(client, "_get_http", get_http)

    with pytest.raises(LLMRateLimitError) as ei:
        await client.complete([{"role": "user", "content": "hi"}])
    msg = str(ei.value)
    assert "rate-limited" in msg.lower()
    assert "try again" in msg.lower()
    await http.aclose()


async def _noop_sleep(_seconds: float) -> None:
    return None
