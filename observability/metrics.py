"""Request-scoped metrics: tokens, retrieval stats, evaluator hooks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class RequestMetrics:
    """Aggregated telemetry for a single user request / orchestration run."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    retrieval_dense_hits: int = 0
    retrieval_bm25_hits: int = 0
    rerank_latency_ms: float = 0.0
    trace: List[Dict[str, Any]] = field(default_factory=list)

    def add_tokens(self, prompt: int, completion: int) -> None:
        self.prompt_tokens += prompt
        self.completion_tokens += completion

    def append_trace(self, agent: str, event: str, payload: Dict[str, Any]) -> None:
        self.trace.append({"agent": agent, "event": event, **payload})


GLOBAL_RECENT: List[Dict[str, Any]] = []


def record_global(summary: Dict[str, Any], max_items: int = 200) -> None:
    """Keep a bounded in-memory ring buffer for dashboards / debug."""
    GLOBAL_RECENT.append(summary)
    while len(GLOBAL_RECENT) > max_items:
        GLOBAL_RECENT.pop(0)
