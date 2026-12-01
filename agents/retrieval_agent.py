"""Retrieval agent: exposes hybrid search + optional graph expansion as an agent step."""

from __future__ import annotations

import copy
import time
from typing import Any, Dict, List, Optional

from configs.settings import get_settings
from retrieval.audit import (
    corpus_document_display_names,
    document_metrics_summary,
    group_records_by_document,
    passage_audit_records,
)
from retrieval.graph_expand import expand_with_graph
from retrieval.doc_scope import merge_document_scope_into_filter, select_document_scope
from retrieval.hybrid import HybridRetriever
from retrieval.models import DocumentChunk, RetrievedPassage
from retrieval.multi_doc import (
    backfill_sources_missing_from_pool,
    detect_all_documents_query,
    detect_cross_document_query,
    ensure_minimum_chunks_per_document,
    quota_merge_after_rerank,
    round_robin_by_document,
    summarize_doc_coverage,
    unique_document_count,
)
from retrieval.reranker import rerank_passages, rerank_passages_per_document


class RetrievalAgent:
    """
    Agent wrapper around HybridRetriever with diagnostics and optional Redis caching.
    """

    def __init__(
        self,
        hybrid: HybridRetriever,
        *,
        use_graph_expand: bool = True,
    ) -> None:
        self._hybrid = hybrid
        self._use_graph_expand = use_graph_expand

    async def run(
        self,
        query: str,
        *,
        metadata_filter: Optional[dict] = None,
        use_web: bool = False,
        comparison_mode: Optional[bool] = None,
        scope_to_relevant_documents: bool = True,
    ) -> tuple[List[RetrievedPassage], Dict[str, Any]]:
        """Return passages and diagnostic dict (timings)."""
        s = get_settings()
        diag: Dict[str, Any] = {}
        n_docs = unique_document_count(self._hybrid._store)

        base_filter = dict(metadata_filter) if metadata_filter else {}
        effective_filter = dict(base_filter)
        restrict_corpora: Optional[set[str]] = None

        explicit_single = base_filter.get("document_id")
        explicit_in = base_filter.get("document_id__in")
        if (
            scope_to_relevant_documents
            and s.auto_document_scoping
            and explicit_single is None
            and explicit_in is None
            and not detect_all_documents_query(query)
        ):
            try:
                scoped, scope_info = select_document_scope(
                    self._hybrid._store,
                    query,
                    min_corpus_docs_trigger=s.doc_scope_min_corpus_docs,
                    top_k_documents=s.doc_scope_top_k_documents,
                    sample_chunks_per_document=s.doc_scope_sample_chunks_per_document,
                )
            except MemoryError as exc:
                scoped, scope_info = None, {
                    "skipped": True,
                    "reason": "scope_memory_error",
                    "message": str(exc)[:200],
                }
            except Exception as exc:
                scoped, scope_info = None, {
                    "skipped": True,
                    "reason": "scope_error",
                    "error": type(exc).__name__,
                    "message": str(exc)[:240],
                }
            diag["document_scope"] = scope_info
            if scoped is not None:
                restrict_corpora = set(scoped)
                effective_filter = merge_document_scope_into_filter(
                    effective_filter,
                    scoped_ids=scoped,
                )

        filter_arg: Optional[dict] = effective_filter if effective_filter else None
        if base_filter:
            # The per-document passes below must stay inside the caller's filter.
            matching = {
                c.document_id
                for c in self._hybrid._store.chunks.values()
                if HybridRetriever._allowed(c, base_filter)
            }
            restrict_corpora = (
                matching if restrict_corpora is None else restrict_corpora & matching
            )

        if comparison_mode is None:
            comparison_mode = n_docs >= 2 and detect_cross_document_query(query)

        t0 = time.perf_counter()

        if comparison_mode and n_docs >= 2:
            passages = self._hybrid.retrieve(
                query,
                metadata_filter=filter_arg,
                top_k_dense=s.comparison_top_k_dense,
                top_k_bm25=s.comparison_top_k_bm25,
                final_top_k=s.comparison_fusion_pool,
            )
            passages = backfill_sources_missing_from_pool(
                self._hybrid,
                query,
                passages,
                per_doc_k=max(4, s.comparison_min_chunks_per_doc + 2),
                restrict_to_document_ids=restrict_corpora,
                base_filter=base_filter,
            )
            passages = round_robin_by_document(passages, s.comparison_balance_pool)
            passages, floor_diag = ensure_minimum_chunks_per_document(
                self._hybrid,
                query,
                passages,
                min_chunks=s.comparison_floor_chunks_per_source_pre_rerank,
                restrict_to_document_ids=restrict_corpora,
                base_filter=base_filter,
            )
            passages = round_robin_by_document(passages, s.comparison_balance_pool)
            diag["retrieval_mode"] = "multi_doc_balanced"
            use_expand = False

            pre_rows = passage_audit_records(passages)
            diag["retrieval_audit"] = {
                "pre_rerank_balanced_pool": {
                    "description": (
                        "After hybrid, backfill, round-robin, per-source floor, second round-robin; "
                        "before cross-encoder."
                    ),
                    "total": len(passages),
                    "by_document": group_records_by_document(pre_rows),
                    "rows": pre_rows,
                },
                "per_document_floor": floor_diag,
            }
        else:
            passages = self._hybrid.retrieve(query, metadata_filter=filter_arg)
            diag["retrieval_mode"] = "standard"
            use_expand = self._use_graph_expand

        dt_ms = (time.perf_counter() - t0) * 1000
        diag["hybrid_ms"] = dt_ms
        diag["initial_k"] = len(passages)
        diag["corpus_document_count"] = n_docs
        diag["comparison_mode"] = comparison_mode

        if use_expand and passages:
            all_chunks = [
                c
                for c in self._hybrid._store.chunks.values()
                if not filter_arg or HybridRetriever._allowed(c, filter_arg)
            ]
            passages = expand_with_graph(passages, all_chunks)
            diag["graph_expand"] = True
        else:
            diag["graph_expand"] = False

        t1 = time.perf_counter()
        if comparison_mode and n_docs >= 2:
            pre_metric_snapshot = [copy.copy(p) for p in passages]
            passages = rerank_passages_per_document(
                query,
                passages,
                top_per_document=s.comparison_rerank_top_per_document,
            )
            post_metric_snapshot = list(passages)
            post_rows = passage_audit_records(passages)
            diag["retrieval_audit"]["post_rerank_per_document"] = {
                "description": (
                    f"Top {s.comparison_rerank_top_per_document} chunks per document_id "
                    "after one cross-encoder batch (no global cut that drops whole sources)."
                ),
                "total": len(passages),
                "by_document": group_records_by_document(post_rows),
                "rows": post_rows,
            }
            passages = quota_merge_after_rerank(
                passages,
                target_k=s.comparison_output_k,
                min_per_doc=s.comparison_min_chunks_per_doc,
            )
            final_ids = {p.chunk.id for p in passages}
            for r in post_rows:
                r["in_final_context"] = r["chunk_id"] in final_ids
            diag["retrieval_audit"]["selection_note"] = (
                "`in_final_context` is True if the chunk survived quota merge into the LLM prompt."
            )
            names = corpus_document_display_names(self._hybrid._store)
            diag["retrieval_audit"]["document_metrics"] = document_metrics_summary(
                display_names=names,
                pre=pre_metric_snapshot,
                post=post_metric_snapshot,
                final=passages,
            )
        else:
            passages = rerank_passages(query, passages, top_k=8)
        diag["rerank_ms"] = (time.perf_counter() - t1) * 1000
        diag["final_k"] = len(passages)
        diag["per_document_coverage"] = summarize_doc_coverage(passages)

        if use_web:
            try:
                from tools.web_search import web_search

                snippets = web_search(query, max_results=3)
                for i, sn in enumerate(snippets):
                    wid = f"web_{i}"
                    ch = DocumentChunk(
                        id=wid,
                        text=sn,
                        source_uri="web://duckduckgo",
                        document_id="web",
                        metadata={"title": "Web snippet", "source": "web"},
                    )
                    passages.append(
                        RetrievedPassage(chunk=ch, rrf_score=0.05, rerank_score=0.0)
                    )
                diag["web_snippets"] = len(snippets)
            except Exception:
                diag["web_snippets"] = 0

        return passages, diag
