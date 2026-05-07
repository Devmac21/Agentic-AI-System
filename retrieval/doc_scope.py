"""Query-time document subset selection to limit retrieval contamination."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

from configs.settings import get_settings
from retrieval.embeddings import encode_texts
from retrieval.exclusion import filter_doc_map_by_exclusion
from retrieval.vector_store import FaissVectorStore

# Avoid pathological query strings blowing up the embedder.
_MAX_QUERY_CHARS = 4000


def _round_robin_pairs(
    by_doc: Dict[str, List[Any]],
    *,
    sample_chunks_per_document: int,
    max_chars: int,
    max_pairs: int,
) -> List[Tuple[str, str]]:
    """Sample up to ``max_pairs`` (doc_id, text_snippet) pairs across documents evenly."""
    sorted_docs = sorted(by_doc.keys())
    chunks_by_doc: Dict[str, List[Any]] = {
        did: sorted(
            chunks,
            key=lambda c: int((c.metadata or {}).get("chunk_index", 0)),
        )[:sample_chunks_per_document]
        for did, chunks in by_doc.items()
    }
    pairs: List[tuple[str, str]] = []
    round_idx = 0
    while len(pairs) < max_pairs:
        progressed = False
        for did in sorted_docs:
            row = chunks_by_doc.get(did) or []
            if round_idx >= len(row):
                continue
            txt = (row[round_idx].text or "").strip()
            if txt:
                pairs.append((did, txt[:max_chars]))
                if len(pairs) >= max_pairs:
                    return pairs
                progressed = True
        round_idx += 1
        if not progressed:
            break
    return pairs


def select_document_scope(
    store: FaissVectorStore,
    query: str,
    *,
    min_corpus_docs_trigger: int,
    top_k_documents: int,
    sample_chunks_per_document: int,
    max_pairs: Optional[int] = None,
    max_chars: Optional[int] = None,
    embed_batch_size: Optional[int] = None,
) -> Tuple[Optional[List[str]], Dict[str, Any]]:
    """
    Pick the top ``top_k_documents`` sources by max dense (cosine) similarity between the
    query and a few sampled chunks per document (round-robin capped for RAM safety).

    Returns:
        (allowed_document_ids or None, diagnostics)
        None means: do not constrain (corpus too small or empty).
    """
    s = get_settings()
    cap_pairs = max_pairs if max_pairs is not None else s.doc_scope_max_encode_pairs
    cap_chars = max_chars if max_chars is not None else s.doc_scope_max_chars_per_chunk
    enc_bs = embed_batch_size if embed_batch_size is not None else min(16, s.embedding_encode_batch_size)

    if not query.strip():
        return None, {"skipped": True, "reason": "empty_query"}

    by_doc: Dict[str, List[Any]] = defaultdict(list)
    for ch in store.chunks.values():
        by_doc[ch.document_id].append(ch)

    by_doc, exclusion_diag = filter_doc_map_by_exclusion(by_doc)
    if not by_doc:
        return None, {
            "skipped": True,
            "reason": "all_documents_excluded_by_label_policy",
            "label_exclusion": exclusion_diag,
        }

    nuniq = len(by_doc)
    if nuniq < min_corpus_docs_trigger:
        return None, {
            "skipped": True,
            "reason": "corpus_below_min_docs",
            "unique_documents": nuniq,
            "min_trigger": min_corpus_docs_trigger,
            "label_exclusion": exclusion_diag,
        }

    pairs = _round_robin_pairs(
        by_doc,
        sample_chunks_per_document=sample_chunks_per_document,
        max_chars=cap_chars,
        max_pairs=cap_pairs,
    )
    if not pairs:
        return None, {
            "skipped": True,
            "reason": "no_chunk_text",
            "label_exclusion": exclusion_diag,
        }

    qtxt = query.strip()[:_MAX_QUERY_CHARS]
    qv = encode_texts([qtxt], batch_size=enc_bs)
    cv = encode_texts([t for _, t in pairs], batch_size=enc_bs)
    sims = (cv @ qv.T).reshape(-1)

    scores: Dict[str, float] = {}
    for (did, _), sim in zip(pairs, sims):
        simf = float(sim)
        scores[did] = max(scores.get(did, float("-inf")), simf)

    ranked_docs = sorted(scores.keys(), key=lambda d: scores[d], reverse=True)[
        :top_k_documents
    ]
    return ranked_docs, {
        "skipped": False,
        "unique_documents_in_corpus": nuniq,
        "pairs_embedded": len(pairs),
        "per_document_scores": {k: round(scores[k], 6) for k in ranked_docs},
        "top_k": top_k_documents,
        "label_exclusion": exclusion_diag,
    }


def merge_document_scope_into_filter(
    base: Optional[dict],
    *,
    scoped_ids: List[str],
) -> dict:
    """Return a copy of ``base`` with ``document_id__in`` intersected if needed."""
    out = dict(base or {})
    existing = out.get("document_id__in")
    if existing is not None:
        allow = set(map(str, existing)) & set(scoped_ids)
        out["document_id__in"] = sorted(allow)
    else:
        out["document_id__in"] = list(scoped_ids)
    return out
