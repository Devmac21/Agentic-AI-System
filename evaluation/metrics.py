"""Offline evaluation helpers (lexical overlap + simple heuristics)."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Dict, List, Sequence, Set

from retrieval.models import RetrievedPassage


def token_set(text: str) -> Set[str]:
    return set(re.findall(r"[A-Za-z0-9_]+", text.lower()))


@dataclass
class EvalScores:
    faithfulness: float
    answer_relevance: float
    retrieval_recall: float
    hallucination_risk: float

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


def faithfulness_score(answer: str, context: str) -> float:
    """Share of answer tokens that appear in context (coarse proxy)."""
    a, c = token_set(answer), token_set(context)
    if not a:
        return 1.0
    inter = len(a & c) / len(a)
    return max(0.0, min(1.0, inter))


def answer_relevance_score(query: str, answer: str) -> float:
    q, a = token_set(query), token_set(answer)
    if not a or not q:
        return 0.0
    return len(q & a) / len(q)


def retrieval_recall_score(
    query: str,
    passages: Sequence[RetrievedPassage],
) -> float:
    """Fraction of query tokens 'hit' by union of passage tokens."""
    if not passages:
        return 0.0
    q = token_set(query)
    union: Set[str] = set()
    for p in passages:
        union |= token_set(p.chunk.text)
    if not q:
        return 1.0
    return len(q & union) / len(q)


def hallucination_risk_score(answer: str, context: str) -> float:
    """Higher when answer contains many tokens not present in context."""
    a, c = token_set(answer), token_set(context)
    if not a:
        return 0.0
    novel = a - c
    return max(0.0, min(1.0, len(novel) / len(a)))


def run_eval_bundle(
    query: str,
    answer: str,
    context: str,
    passages: Sequence[RetrievedPassage],
) -> EvalScores:
    """Aggregate evaluator suite."""
    return EvalScores(
        faithfulness=faithfulness_score(answer, context),
        answer_relevance=answer_relevance_score(query, answer),
        retrieval_recall=retrieval_recall_score(query, passages),
        hallucination_risk=hallucination_risk_score(answer, context),
    )
