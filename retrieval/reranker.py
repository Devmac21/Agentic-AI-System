"""Cross-encoder reranking with batched predict + truncation (RAM safety)."""

from __future__ import annotations

from functools import lru_cache
from typing import List, Sequence

from configs.settings import get_settings
from retrieval.models import RetrievedPassage


@lru_cache(maxsize=1)
def _cross_encoder():
    from sentence_transformers import CrossEncoder

    model_id = get_settings().reranker_model
    return CrossEncoder(model_id)


def _clip(s: str, max_chars: int) -> str:
    t = (s or "").strip()
    if len(t) <= max_chars:
        return t
    return t[: max_chars - 1] + "…"


def rerank_passages(
    query: str,
    passages: Sequence[RetrievedPassage],
    top_k: int,
) -> List[RetrievedPassage]:
    """Rerank using a cross-encoder; updates rerank_score on each passage."""
    if not passages:
        return []
    s = get_settings()
    q = _clip(query, s.rerank_max_query_chars)
    pairs = [[q, _clip(p.chunk.text, s.rerank_max_passage_chars)] for p in passages]
    ce = _cross_encoder()
    scores = ce.predict(
        pairs,
        batch_size=min(s.rerank_predict_batch_size, len(pairs)),
        show_progress_bar=False,
    )
    ranked = list(passages)
    for p, sc in zip(ranked, scores):
        p.rerank_score = float(sc)
    ranked.sort(key=lambda x: x.rerank_score or 0.0, reverse=True)
    return list(ranked[:top_k])


def rerank_passages_per_document(
    query: str,
    passages: Sequence[RetrievedPassage],
    top_per_document: int,
) -> List[RetrievedPassage]:
    """
    Score all query–passage pairs in mini-batches; keep only the top ``top_per_document`` chunks
    **within each** ``document_id``.
    """
    if not passages:
        return []
    s = get_settings()
    q = _clip(query, s.rerank_max_query_chars)
    lst = list(passages)
    ce = _cross_encoder()
    pairs = [[q, _clip(p.chunk.text, s.rerank_max_passage_chars)] for p in lst]
    scores = ce.predict(
        pairs,
        batch_size=min(s.rerank_predict_batch_size, max(1, len(pairs))),
        show_progress_bar=False,
    )
    for p, sc in zip(lst, scores):
        p.rerank_score = float(sc)

    from collections import defaultdict

    by_doc: dict[str, list[RetrievedPassage]] = defaultdict(list)
    for p in lst:
        by_doc[p.chunk.document_id].append(p)

    out: List[RetrievedPassage] = []
    for doc_id in sorted(by_doc.keys()):
        group = sorted(
            by_doc[doc_id],
            key=lambda x: x.rerank_score or 0.0,
            reverse=True,
        )[: max(1, top_per_document)]
        out.extend(group)
    return out
