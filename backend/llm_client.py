"""Async LLM client with OpenAI compatibility and deterministic stub fallback."""

from __future__ import annotations

import hashlib
import json
from typing import Any, AsyncIterator, List, Optional

import httpx

from configs.settings import get_settings


class LLMClient:
    """Thin async wrapper around OpenAI Chat Completions (streaming optional)."""

    def __init__(self) -> None:
        self._settings = get_settings()
        self._client: Optional[httpx.AsyncClient] = None

    async def _get_http(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(timeout=120.0)
        return self._client

    def _auth_headers(self) -> dict[str, str]:
        """Authorization header only when a key is set (local servers often omit it)."""
        key = self._settings.openai_api_key
        if key:
            return {"Authorization": f"Bearer {key}"}
        return {}

    async def aclose(self) -> None:
        if self._client and not self._client.is_closed:
            await self._client.aclose()

    def _stub_completion(
        self,
        messages: List[dict[str, str]],
        response_format: Optional[dict[str, Any]] = None,
    ) -> str:
        """Deterministic pseudo-output for CI and offline demos."""
        payload = json.dumps({"messages": messages}, sort_keys=True)
        h = hashlib.sha256(payload.encode()).hexdigest()[:12]
        if response_format and "json_schema" in str(response_format):
            schema_hint = response_format.get("json_schema", {}).get("schema", {})
            if "steps" in str(schema_hint).lower():
                return json.dumps(
                    {
                        "steps": [
                            {"id": "s1", "action": "retrieve", "detail": "hybrid_rag"},
                            {"id": "s2", "action": "analyze", "detail": "reason_over_context"},
                            {"id": "s3", "action": "report", "detail": "structured_answer"},
                        ],
                        "notes": f"stub_plan_{h}",
                    }
                )
            return json.dumps({"result": f"stub_json_{h}"})
        last_user = next(
            (m["content"] for m in reversed(messages) if m.get("role") == "user"),
            "",
        )
        sys0 = next((m["content"] for m in messages if m.get("role") == "system"), "")
        if "planning agent" in sys0.lower():
            return json.dumps(
                {
                    "steps": [
                        {"id": "s1", "action": "retrieve", "detail": "hybrid_rag"},
                        {"id": "s2", "action": "analyze", "detail": "reason_over_context"},
                        {"id": "s3", "action": "report", "detail": "structured_answer"},
                    ],
                    "notes": f"stub_plan_{h}",
                }
            )
        return f"[stub-{h}] {last_user[:500]}"

    async def complete(
        self,
        messages: List[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 4096,
        response_format: Optional[dict[str, Any]] = None,
    ) -> tuple[str, dict[str, Any]]:
        """
        Return assistant text and usage metadata.

        Returns:
            (text, meta) where meta includes token counts when available.
        """
        if self._settings.effective_stub_mode():
            text = self._stub_completion(messages, response_format=response_format)
            return text, {"prompt_tokens": 0, "completion_tokens": 0, "model": "stub"}

        client = await self._get_http()
        body: dict[str, Any] = {
            "model": self._settings.chat_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_format:
            body["response_format"] = response_format

        r = await client.post(
            f"{self._settings.openai_base_url.rstrip('/')}/chat/completions",
            headers=self._auth_headers(),
            json=body,
        )
        r.raise_for_status()
        data = r.json()
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError("LLM returned no choices in chat/completions response")
        msg = choices[0].get("message") or {}
        raw = msg.get("content")
        choice = "" if raw is None else str(raw)
        usage = data.get("usage") or {}
        meta = {
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
            "model": data.get("model", self._settings.chat_model),
        }
        return choice, meta

    async def stream_complete(
        self,
        messages: List[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 4096,
    ) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        """Yield (delta_text, partial_meta) chunks."""
        if self._settings.effective_stub_mode():
            text = self._stub_completion(messages)
            for i in range(0, len(text), 40):
                yield text[i : i + 40], {"model": "stub"}
            return

        client = await self._get_http()
        body = {
            "model": self._settings.chat_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        async with client.stream(
            "POST",
            f"{self._settings.openai_base_url.rstrip('/')}/chat/completions",
            headers=self._auth_headers(),
            json=body,
        ) as r:
            r.raise_for_status()
            async for line in r.aiter_lines():
                if not line or not line.startswith("data: "):
                    continue
                payload = line[6:]
                if payload.strip() == "[DONE]":
                    break
                try:
                    j = json.loads(payload)
                    delta = j["choices"][0]["delta"].get("content") or ""
                    if delta:
                        yield delta, {"model": self._settings.chat_model}
                except (json.JSONDecodeError, KeyError, IndexError):
                    continue
