"""Hard-drop documents/chunks from retrieval based on configurable label patterns.

Prevents unrelated uploads (e.g. resumes, stray PDFs) from entering dense/BM25 pools
even when multi-doc balancing would otherwise pull them in.
"""

from __future__ import annotations

import re
from typing import List

from configs.settings import get_settings
from retrieval.models import DocumentChunk
from retrieval.vector_store import FaissVectorStore


def _exclude_patterns() -> List[str]:
    raw = (get_settings().retrieval_exclude_label_substrings or "").strip()
    if not raw:
        return []
    return [p.strip().lower() for p in raw.split(",") if p.strip()]


def _label_haystack(meta: dict) -> str:
    parts = [
        str(meta.get("title") or ""),
        str(meta.get("canonical_label") or ""),
        str(meta.get("original_filename") or ""),
        str(meta.get("source_uri") or ""),
    ]
    return " ".join(parts).lower()


def _matches(pattern: str, haystack: str) -> bool:
    """Whole-word match, so "cv" hits "john_cv.pdf" but not "cvs_report" or "opencv"."""
    plural = "s?" if len(pattern) > 2 else ""
    return bool(re.search(rf"(?<![a-z]){re.escape(pattern)}{plural}(?![a-z])", haystack))


def chunk_excluded_from_retrieval(chunk: DocumentChunk) -> bool:
    """True if this chunk's metadata matches a configured exclusion substring."""
    patterns = _exclude_patterns()
    if not patterns:
        return False
    hay = _label_haystack(chunk.metadata or {})
    if not hay.strip():
        return False
    return any(_matches(p, hay) for p in patterns)


def excluded_document_ids(store: FaissVectorStore) -> set[str]:
    """Document IDs for which at least one chunk is excluded (whole source dropped)."""
    patterns = _exclude_patterns()
    if not patterns:
        return set()
    bad: set[str] = set()
    for ch in store.chunks.values():
        if chunk_excluded_from_retrieval(ch):
            bad.add(ch.document_id)
    return bad


def filter_doc_map_by_exclusion(
    by_doc: dict[str, list],
) -> tuple[dict[str, list], dict[str, object]]:
    """
    Remove document groups whose representative metadata matches exclusion patterns.
    Used by document-scope selection so excluded sources never enter scoring.
    """
    patterns = _exclude_patterns()
    if not patterns:
        return by_doc, {"exclusion_active": False}
    dropped: list[str] = []
    kept: dict[str, list] = {}
    for did, chunks in by_doc.items():
        if not chunks:
            continue
        sample = chunks[0]
        if chunk_excluded_from_retrieval(sample):
            dropped.append(did)
            continue
        kept[did] = chunks
    return kept, {
        "exclusion_active": True,
        "patterns": patterns,
        "dropped_document_ids": dropped,
        "dropped_count": len(dropped),
    }
