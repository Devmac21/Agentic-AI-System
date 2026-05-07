"""Text chunking strategies built on LangChain splitters."""

from __future__ import annotations

import hashlib
import uuid
from typing import Iterable, List, Optional

from langchain_text_splitters import RecursiveCharacterTextSplitter

from configs.settings import get_settings
from retrieval.models import DocumentChunk


def stable_chunk_id(document_id: str, text: str, ordinal: int) -> str:
    """Deterministic id so re-ingestion can be deduplicated if needed."""
    h = hashlib.sha256(f"{document_id}|{ordinal}|{text[:200]}".encode()).hexdigest()[:16]
    return f"chk_{h}"


def chunk_document(
    full_text: str,
    document_id: str,
    source_uri: str,
    *,
    title: Optional[str] = None,
    extra_metadata: Optional[dict] = None,
) -> List[DocumentChunk]:
    """
    Split a document into overlapping chunks with recursive structure awareness.

    Args:
        full_text: Raw document text.
        document_id: Logical document identifier.
        source_uri: URI or path for citations.
        title: Optional display title.
        extra_metadata: Additional metadata merged per chunk.
    """
    settings = get_settings()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    splits = splitter.split_text(full_text)
    chunks: List[DocumentChunk] = []
    base_meta = dict(extra_metadata or {})
    if title:
        base_meta["title"] = title
    base_meta["document_id"] = document_id

    for i, segment in enumerate(splits):
        meta = {**base_meta, "chunk_index": i}
        cid = stable_chunk_id(document_id, segment, i)
        chunks.append(
            DocumentChunk(
                id=cid,
                text=segment,
                source_uri=source_uri,
                document_id=document_id,
                metadata=meta,
            )
        )
    return chunks


def new_document_id() -> str:
    """Generate a unique document id for uploads."""
    return str(uuid.uuid4())
