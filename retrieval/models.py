"""Shared data models for chunks and retrieval results."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class DocumentChunk:
    """A text segment with stable id and rich metadata for filtering and citations."""

    id: str
    text: str
    source_uri: str
    document_id: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def citation_label(self) -> str:
        """Human-readable short label for UI and inline references."""
        title = self.metadata.get("title") or self.document_id
        page = self.metadata.get("page")
        sec = self.metadata.get("section")
        parts = [title]
        if page is not None:
            parts.append(f"p.{page}")
        if sec:
            parts.append(str(sec))
        return " · ".join(parts)


@dataclass
class RetrievedPassage:
    """Chunk plus scores from hybrid retrieval and optional reranking."""

    chunk: DocumentChunk
    dense_score: float = 0.0
    bm25_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: Optional[float] = None

    def to_api_dict(self) -> Dict[str, Any]:
        meta = dict(self.chunk.metadata)
        meta.setdefault("document_id", self.chunk.document_id)
        d: Dict[str, Any] = {
            "chunk_id": self.chunk.id,
            "text": self.chunk.text,
            "source_uri": self.chunk.source_uri,
            "metadata": meta,
            "scores": {
                "dense": self.dense_score,
                "bm25": self.bm25_score,
                "rrf": self.rrf_score,
                "rerank": self.rerank_score,
            },
        }
        return d
