"""FAISS-backed dense store with JSONL chunk persistence."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import faiss

from configs.settings import get_settings
from retrieval.embeddings import encode_texts
from retrieval.models import DocumentChunk


log = logging.getLogger(__name__)


class FaissVectorStore:
    """FAISS index + ordered id mapping + on-disk chunk registry."""

    def __init__(self, index_path: Optional[Path] = None, chunks_path: Optional[Path] = None) -> None:
        s = get_settings()
        self.index_path = Path(index_path or s.vector_index_path)
        self.chunks_path = Path(chunks_path or s.chunks_store_path)
        self.order_path = self.index_path.with_name(self.index_path.stem + ".order.json")
        self._dim: Optional[int] = None
        self._index: Optional[faiss.IndexFlatIP] = None
        self._id_to_chunk: Dict[str, DocumentChunk] = {}
        self._faiss_ids: List[str] = []
        self._load()

    def _rebuild_index_from_chunks(self) -> None:
        """Rebuild dense index to recover from order/index drift."""
        ids = sorted(self._id_to_chunk.keys())
        if not ids:
            self._index = None
            self._faiss_ids = []
            return
        texts = [self._id_to_chunk[i].text for i in ids]
        vecs = encode_texts(texts)
        self._dim = int(vecs.shape[1])
        self._index = faiss.IndexFlatIP(self._dim)
        self._index.add(vecs)
        self._faiss_ids = ids

    def _load(self) -> None:
        if self.chunks_path.exists():
            with open(self.chunks_path, encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    ch = DocumentChunk(
                        id=row["id"],
                        text=row["text"],
                        source_uri=row["source_uri"],
                        document_id=row["document_id"],
                        metadata=row.get("metadata") or {},
                    )
                    self._id_to_chunk[ch.id] = ch
        if self.index_path.exists() and self._id_to_chunk:
            try:
                self._index = faiss.read_index(str(self.index_path))
            except Exception as exc:
                log.warning(
                    "Failed to load FAISS index from %s (%s); rebuilding from chunks.jsonl.",
                    self.index_path,
                    exc,
                )
                self._rebuild_index_from_chunks()
                try:
                    self.save()
                except Exception:
                    log.exception("Could not persist rebuilt FAISS index after recovery.")
                return

            self._dim = self._index.d
            if self.order_path.exists():
                self._faiss_ids = json.loads(self.order_path.read_text(encoding="utf-8"))
            else:
                log.warning(
                    "Missing %s; rebuilding FAISS mapping from sorted chunk ids (legacy store).",
                    self.order_path,
                )
                self._rebuild_index_from_chunks()
                return
            if self._index.ntotal != len(self._faiss_ids):
                log.warning("FAISS rows vs order file mismatch; rebuilding index from chunks.")
                self._rebuild_index_from_chunks()

    def save(self) -> None:
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        if self._index is not None:
            faiss.write_index(self._index, str(self.index_path))
        self.order_path.write_text(json.dumps(self._faiss_ids, ensure_ascii=False), encoding="utf-8")
        with open(self.chunks_path, "w", encoding="utf-8") as f:
            for ch in self._id_to_chunk.values():
                row = {
                    "id": ch.id,
                    "text": ch.text,
                    "source_uri": ch.source_uri,
                    "document_id": ch.document_id,
                    "metadata": ch.metadata,
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    @property
    def chunks(self) -> Dict[str, DocumentChunk]:
        return self._id_to_chunk

    def count_chunks_for_document(self, document_id: str) -> int:
        """Number of indexed chunks for a logical document (for dedupe / metrics)."""
        return sum(1 for c in self._id_to_chunk.values() if c.document_id == document_id)

    def add_chunks(self, chunks: Sequence[DocumentChunk]) -> None:
        if not chunks:
            return
        texts = [c.text for c in chunks]
        vecs = encode_texts(texts)
        if self._index is None:
            self._dim = int(vecs.shape[1])
            self._index = faiss.IndexFlatIP(self._dim)
        for ch, v in zip(chunks, vecs):
            self._id_to_chunk[ch.id] = ch
            self._faiss_ids.append(ch.id)
            self._index.add(v.reshape(1, -1))

    def search(self, query: str, k: int) -> List[Tuple[DocumentChunk, float]]:
        if self._index is None or not self._faiss_ids:
            return []
        q = encode_texts([query])
        scores, idxs = self._index.search(q, min(k, len(self._faiss_ids)))
        out: List[Tuple[DocumentChunk, float]] = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx < 0 or idx >= len(self._faiss_ids):
                continue
            cid = self._faiss_ids[idx]
            ch = self._id_to_chunk.get(cid)
            if ch:
                out.append((ch, float(score)))
        return out

    def delete_document(self, document_id: str) -> int:
        """Rebuild index without chunks for document_id (rare; ingestion usually append-only)."""
        keep = [c for c in self._id_to_chunk.values() if c.document_id != document_id]
        removed = len(self._id_to_chunk) - len(keep)
        self._id_to_chunk = {c.id: c for c in keep}
        self._index = None
        self._faiss_ids = []
        self._rebuild_index_from_chunks()
        return removed
