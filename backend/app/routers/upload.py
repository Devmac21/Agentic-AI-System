"""Document upload for ingestion."""

from __future__ import annotations

import tempfile
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile

from backend.app.deps import get_hybrid, get_vector_store
from ingestion.content_registry import ContentRegistry
from ingestion.parsers import IngestionError
from ingestion.pipeline import ingest_file
from retrieval.exclusion import excluded_document_ids

router = APIRouter(tags=["upload"])


@router.post("/upload")
async def upload(
    file: UploadFile = File(...),
    title: str | None = Form(None),
    use_ocr: str = Form("false"),
    defer_hybrid_refresh: bool = Query(
        False,
        description="If true, skip BM25 corpus rebuild until a later upload with false (multi-file ingest).",
    ),
) -> dict:
    """
    Accept multipart upload, parse, chunk, and index into FAISS + BM25.

    When indexing several files from the UI, send ``defer_hybrid_refresh=true`` on every file except
    the last so BM25Okapi is rebuilt only once (major RAM/CPU save on large corpora).
    """
    ocr_on = str(use_ocr).lower() in ("true", "1", "yes", "on")
    suffix = Path(file.filename or "upload.txt").suffix or ".txt"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = Path(tmp.name)

    try:
        store = get_vector_store()
        hybrid = get_hybrid()
        doc_id, chunks, deduped, content_sha256 = ingest_file(
            tmp_path,
            store,
            title=title,
            use_ocr=ocr_on,
            extra_metadata={"original_filename": file.filename},
        )
        if not defer_hybrid_refresh:
            hybrid.refresh()
        n = len(chunks) if chunks else store.count_chunks_for_document(doc_id)
        reg = ContentRegistry.default()
        canon = reg.get(content_sha256) or {}
        out = {
            "document_id": doc_id,
            "chunks": n,
            "filename": file.filename,
            "deduplicated": deduped,
            "content_sha256": content_sha256,
            "canonical_label": canon.get("canonical_label"),
            "canonical_source_id": content_sha256,
            "hybrid_refresh_deferred": defer_hybrid_refresh,
            "excluded_from_search": doc_id in excluded_document_ids(store),
        }
        return out
    except IngestionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        tmp_path.unlink(missing_ok=True)
