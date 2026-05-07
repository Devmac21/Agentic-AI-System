"""Condense long histories for context window efficiency."""

from __future__ import annotations

from typing import List

from backend.llm_client import LLMClient
from memory.store import ChatMessage, MemoryStore


async def summarize_session(memory: MemoryStore, session_id: str, llm: LLMClient) -> str:
    """Summarize recent turns and persist on the session row."""
    msgs = memory.get_messages(session_id, limit=40)
    lines = [f"{m.role}: {m.content}" for m in msgs[-30:]]
    prompt = (
        "Summarize this research conversation for future context. "
        "Capture user goals, key facts agreed, and open questions.\n\n"
        + "\n".join(lines)
    )
    text, _ = await llm.complete(
        [
            {"role": "system", "content": "You compress dialog into dense bullet summary."},
            {"role": "user", "content": prompt},
        ],
        max_tokens=512,
    )
    memory.set_summary(session_id, text)
    return text


def conversation_snippet(
    memory: MemoryStore,
    session_id: str,
    max_chars: int = 6000,
) -> str:
    """Build prompt context: optional summary + recent messages."""
    summary = memory.get_summary(session_id)
    msgs = memory.get_messages(session_id, limit=30)
    parts: List[str] = []
    if summary:
        parts.append(f"Prior session summary:\n{summary}\n")
    for m in msgs:
        parts.append(f"{m.role}: {m.content}")
    text = "\n".join(parts)
    if len(text) > max_chars:
        text = text[-max_chars:]
    return text
