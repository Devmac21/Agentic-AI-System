"""Ingestion pipeline: parse → chunk → index."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Optional

from ingestion.content_registry import ContentRegistry
from ingestion.parsers import (
    SUPPORTED_SUFFIXES,
    IngestionError,
    ParsedDocument,
    read_pdf,
    read_text_file,
)
from retrieval.chunking import chunk_document, new_document_id
from retrieval.models import DocumentChunk
from retrieval.vector_store import FaissVectorStore


def ingest_file(
    path: Path,
    store: FaissVectorStore,
    *,
    title: Optional[str] = None,
    use_ocr: bool = False,
    extra_metadata: Optional[dict] = None,
    registry: Optional[ContentRegistry] = None,
) -> tuple[str, list[DocumentChunk], bool, str]:
    """
    Ingest a single file into the vector store.

    Same file bytes (SHA-256) reuse the existing document_id and do not duplicate
    chunks in the index.

    Returns:
        (document_id, chunks, deduplicated, content_sha256_hex)
    """
    path = Path(path)
    raw = path.read_bytes()
    content_sha256 = hashlib.sha256(raw).hexdigest()
    reg = registry or ContentRegistry.default()

    existing = reg.get(content_sha256)
    if existing:
        prev_doc = existing.get("document_id")
        if isinstance(prev_doc, str) and prev_doc:
            n = store.count_chunks_for_document(prev_doc)
            if n > 0:
                return prev_doc, [], True, content_sha256
            reg.remove(content_sha256)

    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise IngestionError("Unsupported file type. Upload a PDF, TXT or MD file.")
    parsed: ParsedDocument
    if suffix == ".pdf":
        try:
            parsed = read_pdf(path, ocr_fallback=use_ocr)
        except Exception as exc:
            raise IngestionError(
                "This PDF could not be read. It may be damaged or password protected."
            ) from exc
    else:
        parsed = read_text_file(path)
    if not parsed.text.strip():
        hint = (
            " If it is a scan, turn on 'OCR fallback' (needs Tesseract and Poppler installed)."
            if suffix == ".pdf"
            else ""
        )
        raise IngestionError("No readable text was found in this file." + hint)

    document_id = new_document_id()
    meta = dict(extra_metadata or {})
    meta["content_sha256"] = content_sha256
    meta["canonical_source_id"] = content_sha256
    orig_name = meta.get("original_filename") or path.name
    canonical_label = (title or "").strip() or orig_name
    meta["canonical_label"] = canonical_label
    if parsed.ocr_used:
        meta["ocr"] = True
    if title:
        meta["title"] = title
    elif parsed.title:
        meta["title"] = parsed.title

    chunks = chunk_document(
        parsed.text,
        document_id,
        str(path.resolve()),
        title=meta.get("title"),
        extra_metadata=meta,
    )
    store.add_chunks(chunks)
    store.save()
    reg.register(
        content_sha256,
        document_id=document_id,
        canonical_label=canonical_label,
        original_filename=orig_name if isinstance(orig_name, str) else str(orig_name),
        chunk_count=len(chunks),
    )
    return document_id, chunks, False, content_sha256
