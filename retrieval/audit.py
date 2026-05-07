"""Structured retrieval audit rows for debugging cross-document pipelines."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional, Set

from retrieval.models import RetrievedPassage
from retrieval.vector_store import FaissVectorStore


def passage_audit_records(
    passages: List[RetrievedPassage],
    *,
    text_chars: int = 220,
    final_chunk_ids: Optional[Set[str]] = None,
) -> List[Dict[str, Any]]:
    """
    One row per passage for API/UI observability.

    If ``final_chunk_ids`` is provided, sets ``in_final_context`` for each row.
    """
    rows: List[Dict[str, Any]] = []
    for p in passages:
        text = p.chunk.text.replace("\n", " ")[:text_chars]
        row: Dict[str, Any] = {
            "chunk_id": p.chunk.id,
            "document_id": p.chunk.document_id,
            "source_uri": p.chunk.source_uri,
            "title_or_label": p.chunk.citation_label()[:200],
            "text_preview": text + ("..." if len(p.chunk.text) > text_chars else ""),
            "scores": {
                "rrf": round(float(p.rrf_score), 8),
                "dense": round(float(p.dense_score), 8),
                "bm25": round(float(p.bm25_score), 8),
                "rerank": None
                if p.rerank_score is None
                else round(float(p.rerank_score), 8),
            },
        }
        if final_chunk_ids is not None:
            row["in_final_context"] = p.chunk.id in final_chunk_ids
        rows.append(row)
    return rows


def group_records_by_document(
    records: List[Dict[str, Any]],
) -> Dict[str, List[Dict[str, Any]]]:
    """Nest audit rows under ``document_id`` for quick scanning."""
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        grouped[str(r["document_id"])].append(r)
    return dict(sorted(grouped.items(), key=lambda x: x[0]))


def summarize_counts_by_document(passages: List[RetrievedPassage]) -> Dict[str, int]:
    c: Dict[str, int] = defaultdict(int)
    for p in passages:
        c[p.chunk.document_id] += 1
    return dict(c)


def corpus_document_display_names(store: FaissVectorStore) -> Dict[str, str]:
    """Human-readable label per ``document_id`` (title, else filename)."""
    from pathlib import Path

    out: Dict[str, str] = {}
    for c in store.chunks.values():
        did = c.document_id
        if did in out:
            continue
        title = (c.metadata or {}).get("title")
        if title:
            out[did] = str(title)[:200]
        else:
            pth = Path(str(c.source_uri or ""))
            out[did] = (pth.name if c.source_uri else did)[:200]
    return out


def document_metrics_summary(
    *,
    display_names: Dict[str, str],
    pre: List[RetrievedPassage],
    post: List[RetrievedPassage],
    final: Optional[List[RetrievedPassage]] = None,
) -> List[Dict[str, Any]]:
    """
    Aggregated bottleneck table: counts and average RRF / rerank scores per source.
    """
    all_docs = set(display_names.keys())
    for plist in (pre, post, final or []):
        for p in plist:
            all_docs.add(p.chunk.document_id)

    def _avg(vals: List[float]) -> Optional[float]:
        return round(sum(vals) / len(vals), 6) if vals else None

    rows: List[Dict[str, Any]] = []
    for did in sorted(all_docs, key=lambda x: display_names.get(x, x)):
        pre_l = [p for p in pre if p.chunk.document_id == did]
        post_l = [p for p in post if p.chunk.document_id == did]
        fin_l = (
            [p for p in (final or []) if p.chunk.document_id == did]
            if final is not None
            else []
        )

        rrfs = [float(p.rrf_score) for p in pre_l]
        dns = [float(p.dense_score) for p in pre_l]
        bms = [float(p.bm25_score) for p in pre_l]
        rers = [float(p.rerank_score) for p in post_l if p.rerank_score is not None]

        short_id = did if len(did) <= 16 else did[:12] + "..."
        rows.append(
            {
                "document_id": did,
                "display_name": display_names.get(did, short_id),
                "pre_rerank_chunk_count": len(pre_l),
                "post_rerank_chunk_count": len(post_l),
                "final_context_chunk_count": len(fin_l),
                "avg_rrf_pre": _avg(rrfs),
                "avg_dense_pre": _avg(dns),
                "avg_bm25_pre": _avg(bms),
                "avg_rerank_post": _avg(rers),
            }
        )
    return rows
