"""BM25 + dense hybrid retrieval with RRF fusion and metadata filtering."""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence

from rank_bm25 import BM25Okapi

from configs.settings import get_settings
from retrieval.exclusion import chunk_excluded_from_retrieval
from retrieval.models import DocumentChunk, RetrievedPassage
from retrieval.vector_store import FaissVectorStore


def tokenize(s: str) -> List[str]:
    """Lightweight tokenization for BM25."""
    return re.findall(r"[A-Za-z0-9_]+", s.lower())


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]],
    k: int = 60,
) -> Dict[str, float]:
    """Fuse ordered id lists using RRF."""
    scores: Dict[str, float] = {}
    for rnk in rankings:
        for rank, cid in enumerate(rnk, start=1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    return scores


class HybridRetriever:
    """
    Combines FAISS inner-product (cosine when normalized) with BM25Okapi.

    Optional metadata filter applies to both dense and sparse arms before fusion.
    """

    def __init__(self, store: FaissVectorStore) -> None:
        self._store = store
        self._bm25: Optional[BM25Okapi] = None
        self._bm25_ids: List[str] = []
        self._rebuild_bm25()

    def _rebuild_bm25(self) -> None:
        chunks = list(self._store.chunks.values())
        if not chunks:
            self._bm25 = None
            self._bm25_ids = []
            return
        tokenized_corpus = [tokenize(c.text) for c in chunks]
        self._bm25 = BM25Okapi(tokenized_corpus)
        self._bm25_ids = [c.id for c in chunks]

    def refresh(self) -> None:
        """Call after vector store mutates."""
        self._rebuild_bm25()

    @staticmethod
    def _allowed(
        ch: DocumentChunk, metadata_filter: Optional[dict]
    ) -> bool:
        if chunk_excluded_from_retrieval(ch):
            return False
        if not metadata_filter:
            return True
        if "document_id" in metadata_filter:
            if ch.document_id != str(metadata_filter["document_id"]):
                return False
        allowed = metadata_filter.get("document_id__in")
        if allowed is not None:
            allow_set = {str(x) for x in allowed}
            if ch.document_id not in allow_set:
                return False
        for key, val in metadata_filter.items():
            if key in ("document_id", "document_id__in"):
                continue
            if ch.metadata.get(key) != val:
                return False
        return True

    def retrieve(
        self,
        query: str,
        *,
        top_k_dense: Optional[int] = None,
        top_k_bm25: Optional[int] = None,
        final_top_k: Optional[int] = None,
        metadata_filter: Optional[dict] = None,
    ) -> List[RetrievedPassage]:
        """
        Hybrid retrieval with optional metadata_filter (equality on metadata keys).
        """
        settings = get_settings()
        kd = top_k_dense or settings.top_k_dense
        kb = top_k_bm25 or settings.top_k_bm25
        fk = final_top_k or settings.final_top_k
        rrf_k = settings.hybrid_rrf_k

        chunks_map = self._store.chunks

        dense_hits = self._store.search(query, kd * 2)
        dense_hits = [
            (c, s) for c, s in dense_hits if self._allowed(c, metadata_filter)
        ][:kd]
        dense_ids = [c.id for c, _ in dense_hits]
        dense_score_map = {c.id: float(s) for c, s in dense_hits}

        if self._bm25 is None:
            out: List[RetrievedPassage] = []
            for c, _ in dense_hits[:fk]:
                out.append(
                    RetrievedPassage(
                        chunk=c,
                        dense_score=dense_score_map.get(c.id, 0.0),
                        bm25_score=0.0,
                        rrf_score=1.0,
                    )
                )
            return out

        toks = tokenize(query)
        scores = self._bm25.get_scores(toks)
        indexed = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)

        bm25_ids: List[str] = []
        for idx, sc in indexed:
            cid = self._bm25_ids[idx]
            ch = chunks_map.get(cid)
            if ch is None:
                continue
            if not self._allowed(ch, metadata_filter):
                continue
            bm25_ids.append(cid)
            if len(bm25_ids) >= kb:
                break

        rrf_scores = reciprocal_rank_fusion([dense_ids, bm25_ids], k=rrf_k)
        fused = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:fk]

        out = []
        for cid, rrf in fused:
            ch = chunks_map.get(cid)
            if not ch:
                continue
            row = self._bm25_ids.index(cid) if cid in self._bm25_ids else -1
            bm25_s = float(scores[row]) if row >= 0 else 0.0
            out.append(
                RetrievedPassage(
                    chunk=ch,
                    dense_score=dense_score_map.get(cid, 0.0),
                    bm25_score=bm25_s,
                    rrf_score=float(rrf),
                )
            )
        return out
