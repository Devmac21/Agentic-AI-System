"""LLM-as-judge evaluation (grounding / risk) for portfolio-grade quality signals."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, Tuple

from backend.llm_client import LLMClient
from configs.settings import get_settings


_JSON_FENCE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.I)


def _extract_json_object(text: str) -> Dict[str, Any]:
    t = text.strip()
    m = _JSON_FENCE.search(t)
    if m:
        t = m.group(1).strip()
    start, end = t.find("{"), t.rfind("}")
    if start >= 0 and end > start:
        t = t[start : end + 1]
    return json.loads(t)


async def llm_judge_evaluate(
    llm: LLMClient,
    query: str,
    answer: str,
    context: str,
    *,
    max_context_chars: int = 14_000,
    max_answer_chars: int = 8_000,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Ask the chat model to score grounding and completeness vs supplied context.

    Returns:
        (scores dict, usage meta)
    """
    if get_settings().effective_stub_mode():
        return (
            {
                "skipped": True,
                "reason": "llm_stub_mode",
                "groundedness_0_to_5": None,
                "completeness_0_to_5": None,
                "contradiction_with_context": None,
                "brief_rationale": "Stub mode: no judge LLM call.",
            },
            {"prompt_tokens": 0, "completion_tokens": 0},
        )

    c = (context or "")[:max_context_chars]
    a = (answer or "")[:max_answer_chars]
    q = (query or "").strip()

    schema_hint = (
        '{"groundedness_0_to_5": <int 1-5>, '
        '"completeness_0_to_5": <int 1-5>, '
        '"contradiction_with_context": <bool>, '
        '"brief_rationale": "<one sentence>"}'
    )
    messages = [
        {
            "role": "system",
            "content": (
                "You are a strict evaluation judge for RAG systems. "
                "Score ONLY based on the provided context; if the answer adds facts not supported by context, "
                "lower groundedness. Respond with a single JSON object, no markdown, keys exactly: "
                + schema_hint
            ),
        },
        {
            "role": "user",
            "content": f"Question:\n{q}\n\nContext:\n{c}\n\nAnswer to score:\n{a}",
        },
    ]
    text, meta = await llm.complete(messages, temperature=0.0)
    try:
        raw = _extract_json_object(text)
        out = {
            "groundedness_0_to_5": int(raw.get("groundedness_0_to_5", 0)),
            "completeness_0_to_5": int(raw.get("completeness_0_to_5", 0)),
            "contradiction_with_context": bool(raw.get("contradiction_with_context", False)),
            "brief_rationale": str(raw.get("brief_rationale", ""))[:500],
        }
        for k in ("groundedness_0_to_5", "completeness_0_to_5"):
            v = out[k]
            if v < 1:
                out[k] = 1
            if v > 5:
                out[k] = 5
        return out, meta
    except Exception as exc:
        return (
            {
                "parse_error": True,
                "message": str(exc)[:200],
                "raw_preview": text[:400],
            },
            meta,
        )
