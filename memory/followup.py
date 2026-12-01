"""Give short follow-up questions the earlier question they refer to."""

from __future__ import annotations

import re
from typing import Sequence

from memory.store import ChatMessage

_REFERS_BACK = re.compile(
    r"\b(those|them|they|their|that|it|its|which\s+one|which\s+of|the\s+former|the\s+latter|"
    r"what\s+about|how\s+about)\b",
    re.IGNORECASE,
)
_MAX_FOLLOW_UP_WORDS = 15


def expand_follow_up(message: str, history: Sequence[ChatMessage]) -> str:
    """Return ``message``, prefixed with the previous question if it points back to it."""
    if len(message.split()) > _MAX_FOLLOW_UP_WORDS or not _REFERS_BACK.search(message):
        return message
    questions = [m.content for m in history if m.role == "user"]
    # Walk back past earlier follow-ups to the question that named the subject.
    chain: list[str] = []
    for q in reversed(questions[-4:]):
        chain.insert(0, q[:500])
        if len(q.split()) > _MAX_FOLLOW_UP_WORDS or not _REFERS_BACK.search(q):
            break
    if not chain:
        return message
    return f"Earlier question: {' Then: '.join(chain)}\nFollow-up question: {message}"
