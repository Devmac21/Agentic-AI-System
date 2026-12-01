"""Cross-document comparison: detect intent, balance retrieval, and avoid single-source dominance."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any, Dict, List, Optional

from retrieval.exclusion import excluded_document_ids
from retrieval.hybrid import HybridRetriever
from retrieval.models import RetrievedPassage
from retrieval.vector_store import FaissVectorStore


_COMPARISON_INTENT = re.compile(
    r"\b(compare|comparison|comparing|contrast|"
    r"across\s+(all\s+)?(the\s+)?((three|four|five|several|multiple)\s+)?(docs?|documents?|sources?|files?)|"
    r"across\s+all\s+three\b|"
    r"between\s+(the\s+)?(docs?|documents?|pdfs?|files?)|each\s+document|every\s+document|all\s+three\b|"
    r"all\s+(my\s+)?uploaded|multi[- ]?document|multi[- ]?source|versus|\bvs\.?\b|"
    r"relative\s+to\s+each\s+other|similarities\s+and\s+differences|"
    # Common user phrasing: "are these two PDFs similar / have similarities / overlap"
    r"similarit(?:y|ies)|similar\b|alike|overlap(?:s|ping)?|"
    r"these\s+two\s+(pdfs?|docs?|documents?|files?|uploads?)|"
    r"both\s+(pdfs?|docs?|documents?|files?|uploads?)|"
    r"two\s+(uploaded\s+)?(pdfs?|docs?|documents?|files?))\b",
    re.IGNORECASE,
)


def detect_cross_document_query(query: str) -> bool:
    """Heuristic: user wants balanced coverage across indexed sources."""
    return bool(_COMPARISON_INTENT.search(query))


def unique_document_count(store: FaissVectorStore) -> int:
    return len({c.document_id for c in store.chunks.values()})


def summarize_doc_coverage(passages: List[RetrievedPassage]) -> Dict[str, int]:
    """Chunk counts per document_id for diagnostics."""
    counts: Dict[str, int] = defaultdict(int)
    for p in passages:
        counts[p.chunk.document_id] += 1
    return dict(sorted(counts.items(), key=lambda x: -x[1]))


def backfill_sources_missing_from_pool(
    hybrid: HybridRetriever,
    query: str,
    passages: List[RetrievedPassage],
    *,
    per_doc_k: int = 6,
    restrict_to_document_ids: Optional[set[str]] = None,
) -> List[RetrievedPassage]:
    """
    If global fusion never surfaced chunks for a corpus document (common for OCR/noisy PDFs),
    pull a dedicated mini-pool per missing ``document_id`` so comparison can still run.
    """
    corpus_ids = {c.document_id for c in hybrid._store.chunks.values()}
    corpus_ids -= excluded_document_ids(hybrid._store)
    if restrict_to_document_ids is not None:
        corpus_ids &= restrict_to_document_ids
    present = {p.chunk.document_id for p in passages}
    missing = corpus_ids - present
    if not missing:
        return passages
    merged: List[RetrievedPassage] = list(passages)
    for did in sorted(missing):
        # Targeted hybrid search within one document
        extra = hybrid.retrieve(
            query,
            metadata_filter={"document_id": did},
            top_k_dense=max(20, per_doc_k * 4),
            top_k_bm25=max(20, per_doc_k * 4),
            final_top_k=per_doc_k,
        )
        merged.extend(extra)
    return merged


def ensure_minimum_chunks_per_document(
    hybrid: HybridRetriever,
    query: str,
    passages: List[RetrievedPassage],
    *,
    min_chunks: int,
    restrict_to_document_ids: Optional[set[str]] = None,
) -> tuple[List[RetrievedPassage], Dict[str, Any]]:
    """
    Hierarchical-style floor: each indexed source contributes at least ``min_chunks``
    candidates (when the store has enough distinct chunks) before cross-encoder scoring.

    Complements ``backfill_sources_missing_from_pool`` (zero presence) with **thin**
    presence (1 chunk that would lose globally to a dense PDF).
    """
    counts: Dict[str, int] = defaultdict(int)
    seen: set[str] = set()
    for p in passages:
        seen.add(p.chunk.id)
        counts[p.chunk.document_id] += 1

    corpus_ids = {c.document_id for c in hybrid._store.chunks.values()}
    corpus_ids -= excluded_document_ids(hybrid._store)
    if restrict_to_document_ids is not None:
        corpus_ids &= restrict_to_document_ids
    merged: List[RetrievedPassage] = list(passages)

    for did in sorted(corpus_ids):
        iterations = 0
        while counts.get(did, 0) < min_chunks and iterations < 12:
            iterations += 1
            need = min_chunks - counts.get(did, 0)
            extra = hybrid.retrieve(
                query,
                metadata_filter={"document_id": did},
                top_k_dense=55,
                top_k_bm25=55,
                final_top_k=max(need + 6, 10),
            )
            added_any = False
            for p in extra:
                if p.chunk.id in seen:
                    continue
                seen.add(p.chunk.id)
                merged.append(p)
                counts[did] = counts.get(did, 0) + 1
                added_any = True
                if counts[did] >= min_chunks:
                    break
            if not added_any:
                break

    still_short = sorted(d for d in corpus_ids if counts.get(d, 0) < min_chunks)
    diag: Dict[str, Any] = {
        "floor_target_per_document": min_chunks,
        "chunk_counts_after_floor": dict(sorted(counts.items(), key=lambda x: x[0])),
        "documents_below_floor": still_short,
    }
    return merged, diag


def round_robin_by_document(
    passages: List[RetrievedPassage],
    max_chunks: int,
) -> List[RetrievedPassage]:
    """
    Interleave top passages per document in RRF order so long/dense docs do not fill the pool.

    Within each document, passages stay sorted by ``rrf_score`` descending.
    """
    if not passages or max_chunks <= 0:
        return []
    by_doc: Dict[str, List[RetrievedPassage]] = defaultdict(list)
    for p in passages:
        by_doc[p.chunk.document_id].append(p)
    for doc in by_doc:
        by_doc[doc].sort(key=lambda x: x.rrf_score, reverse=True)
    doc_keys = sorted(by_doc.keys(), key=lambda d: by_doc[d][0].rrf_score if by_doc[d] else 0.0, reverse=True)
    out: List[RetrievedPassage] = []
    round_idx = 0
    while len(out) < max_chunks:
        progressed = False
        for d in doc_keys:
            row = by_doc[d]
            if round_idx < len(row):
                out.append(row[round_idx])
                progressed = True
                if len(out) >= max_chunks:
                    return out
        round_idx += 1
        if not progressed:
            break
    return out


def _score_passage(p: RetrievedPassage) -> float:
    if p.rerank_score is not None:
        return float(p.rerank_score)
    return float(p.rrf_score)


def quota_merge_after_rerank(
    passages: List[RetrievedPassage],
    *,
    target_k: int,
    min_per_doc: int,
) -> List[RetrievedPassage]:
    """
    Guarantee each document at least ``min_per_doc`` chunks (when available), then fill by score.

    Prevents the cross-encoder from keeping only one semantically dense document.
    """
    if not passages:
        return []
    by_doc: Dict[str, List[RetrievedPassage]] = defaultdict(list)
    for p in passages:
        by_doc[p.chunk.document_id].append(p)
    for d in by_doc:
        by_doc[d].sort(key=_score_passage, reverse=True)

    n_docs = len(by_doc)
    # Do not promise more minimum slots than we have budget for
    m = min(min_per_doc, max(1, target_k // max(n_docs, 1)))
    selected_ids: set[str] = set()
    out: List[RetrievedPassage] = []

    for layer in range(m):
        for d in sorted(by_doc.keys()):
            lst = by_doc[d]
            if layer < len(lst):
                ch = lst[layer]
                if ch.chunk.id not in selected_ids:
                    selected_ids.add(ch.chunk.id)
                    out.append(ch)
                    if len(out) >= target_k:
                        return out

    pool: List[RetrievedPassage] = [
        p for d in by_doc for p in by_doc[d] if p.chunk.id not in selected_ids
    ]
    pool.sort(key=_score_passage, reverse=True)
    for p in pool:
        if len(out) >= target_k:
            break
        if p.chunk.id not in selected_ids:
            selected_ids.add(p.chunk.id)
            out.append(p)
    return out[:target_k]
