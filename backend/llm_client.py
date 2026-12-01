"""Async LLM client with OpenAI compatibility and deterministic stub fallback."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from typing import Any, AsyncIterator, List, Optional

import httpx

from configs.settings import get_settings

log = logging.getLogger(__name__)

# Transient provider / gateway failures worth retrying.
_RETRYABLE_STATUS = frozenset({429, 503})
_MAX_ATTEMPTS = 5
_BASE_BACKOFF_S = 0.75
_MAX_BACKOFF_S = 20.0


class LLMRateLimitError(RuntimeError):
    """Raised when the LLM provider keeps returning 429/503 after retries."""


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

    def _completions_url(self) -> str:
        return f"{self._settings.openai_base_url.rstrip('/')}/chat/completions"

    @staticmethod
    def _retry_delay_seconds(attempt: int, response: httpx.Response) -> float:
        """Exponential backoff; honor Retry-After when the provider sends it."""
        header = response.headers.get("retry-after")
        if header:
            try:
                return min(_MAX_BACKOFF_S, max(0.1, float(header)))
            except ValueError:
                pass
        delay = _BASE_BACKOFF_S * (2 ** (attempt - 1))
        return min(_MAX_BACKOFF_S, delay)

    @staticmethod
    def _rate_limit_message(status_code: int, attempts: int, detail: str) -> str:
        clean = (detail or "").strip()
        if len(clean) > 280:
            clean = clean[:280] + "…"
        suffix = f" Provider said: {clean}" if clean else ""
        return (
            f"LLM provider rate-limited or unavailable after {attempts} attempts "
            f"(HTTP {status_code}). Please wait a moment and try again.{suffix}"
        )

    async def _post_with_retries(
        self,
        *,
        json_body: dict[str, Any],
    ) -> httpx.Response:
        """POST chat/completions with exponential backoff on 429/503."""
        client = await self._get_http()
        url = self._completions_url()
        headers = self._auth_headers()
        last: Optional[httpx.Response] = None

        for attempt in range(1, _MAX_ATTEMPTS + 1):
            r = await client.post(url, headers=headers, json=json_body)
            last = r
            if r.status_code not in _RETRYABLE_STATUS:
                return r
            if attempt >= _MAX_ATTEMPTS:
                break
            delay = self._retry_delay_seconds(attempt, r)
            log.warning(
                "LLM HTTP %s on attempt %s/%s; retrying in %.2fs",
                r.status_code,
                attempt,
                _MAX_ATTEMPTS,
                delay,
            )
            await asyncio.sleep(delay)

        assert last is not None
        raise LLMRateLimitError(
            self._rate_limit_message(last.status_code, _MAX_ATTEMPTS, last.text)
        )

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

        body: dict[str, Any] = {
            "model": self._settings.chat_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_format:
            body["response_format"] = response_format

        r = await self._post_with_retries(json_body=body)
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
        url = self._completions_url()
        headers = self._auth_headers()
        last_status = 0
        last_detail = ""

        for attempt in range(1, _MAX_ATTEMPTS + 1):
            async with client.stream("POST", url, headers=headers, json=body) as r:
                if r.status_code in _RETRYABLE_STATUS:
                    # Must read/close before retrying; capture detail for final error.
                    last_status = r.status_code
                    try:
                        last_detail = (await r.aread()).decode("utf-8", errors="replace")
                    except Exception:
                        last_detail = ""
                    if attempt >= _MAX_ATTEMPTS:
                        break
                    delay = self._retry_delay_seconds(attempt, r)
                    log.warning(
                        "LLM stream HTTP %s on attempt %s/%s; retrying in %.2fs",
                        r.status_code,
                        attempt,
                        _MAX_ATTEMPTS,
                        delay,
                    )
                    await asyncio.sleep(delay)
                    continue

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
                return

        raise LLMRateLimitError(
            self._rate_limit_message(last_status or 429, _MAX_ATTEMPTS, last_detail)
        )
