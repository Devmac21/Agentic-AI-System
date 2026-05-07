"""Hard retrieval exclusion by document label patterns."""

from __future__ import annotations

from retrieval.hybrid import HybridRetriever
from retrieval.models import DocumentChunk


def _fresh_settings():
    from configs.settings import get_settings

    get_settings.cache_clear()
    return get_settings()


def test_empty_metadata_not_excluded():
    """No title/filename: nothing to match; chunk stays eligible."""
    _fresh_settings()
    ch = DocumentChunk(
        id="x",
        text="t",
        source_uri="",
        document_id="d",
        metadata={},
    )
    assert HybridRetriever._allowed(ch, None)


def test_resume_in_title_blocked_by_default_policy():
    _fresh_settings()
    ch = DocumentChunk(
        id="x",
        text="t",
        source_uri="s",
        document_id="d",
        metadata={"title": "Jane Resume — Staff Engineer"},
    )
    assert not HybridRetriever._allowed(ch, None)


def test_exclusion_disabled_when_env_empty(monkeypatch):
    monkeypatch.setenv("RETRIEVAL_EXCLUDE_LABEL_SUBSTRINGS", "")
    _fresh_settings()
    ch = DocumentChunk(
        id="x",
        text="t",
        source_uri="s",
        document_id="d",
        metadata={"title": "Jane Resume — Staff Engineer"},
    )
    assert HybridRetriever._allowed(ch, None)
