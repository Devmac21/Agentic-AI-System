"""Regressions found while testing uploads, filters, follow-ups and blank replies."""

import pytest

from agents.report import ReportAgent
from configs.settings import get_settings
from ingestion.parsers import IngestionError, read_text_file
from ingestion.pipeline import ingest_file
from memory.followup import expand_follow_up
from memory.store import MemoryStore
from retrieval.exclusion import chunk_excluded_from_retrieval
from retrieval.hybrid import HybridRetriever
from retrieval.models import DocumentChunk
from retrieval.multi_doc import detect_all_documents_query


@pytest.fixture(autouse=True)
def _fresh_settings():
    """Other tests change the cached settings; start each test from the real ones."""
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _chunk(name, **meta):
    meta.setdefault("original_filename", name)
    return DocumentChunk(id="c", text="t", source_uri="u", document_id="d1", metadata=meta)


@pytest.mark.parametrize("name", ["john_resume.pdf", "CV.pdf", "jane-cv-2026.pdf", "resumes.txt"])
def test_resume_names_are_excluded(name):
    assert chunk_excluded_from_retrieval(_chunk(name))


@pytest.mark.parametrize("name", ["mycvs_pharmacy_report.txt", "opencv_notes.md", "cvs_q1.pdf"])
def test_names_merely_containing_cv_are_searchable(name):
    assert not chunk_excluded_from_retrieval(_chunk(name))


def test_all_documents_phrases():
    assert detect_all_documents_query("Compare all documents")
    assert detect_all_documents_query("summarize each of the uploaded files")
    assert detect_all_documents_query("compare all 6 reports")
    assert not detect_all_documents_query("Compare these two documents")


def test_filter_checks_every_key():
    ch = _chunk("a.txt", year=2025)
    assert HybridRetriever._allowed(ch, {"document_id": "d1", "year": 2025})
    assert not HybridRetriever._allowed(ch, {"document_id": "d1", "year": 2024})


@pytest.mark.parametrize(
    "name,data",
    [("empty.txt", b""), ("broken.pdf", b"not a pdf"), ("pic.png", b"\x89PNG"), ("bin.txt", b"a\x00b")],
)
def test_unreadable_uploads_are_rejected(tmp_path, name, data):
    path = tmp_path / name
    path.write_bytes(data)
    # store is None: a rejected file must never reach the index.
    with pytest.raises(IngestionError):
        ingest_file(path, None, registry=type("R", (), {"get": lambda self, h: None})())


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "cp1252", "utf-16"])
def test_text_encodings_are_decoded(tmp_path, encoding):
    path = tmp_path / "a.txt"
    path.write_bytes("caf\u00e9 notes".encode(encoding))
    assert read_text_file(path).text == "caf\u00e9 notes"


def test_follow_up_carries_the_earlier_question(tmp_path):
    memory = MemoryStore(tmp_path / "m.db")
    sid = memory.new_session()
    memory.append_message(sid, "user", "How do the coffee and tea guides differ?")
    memory.append_message(sid, "assistant", "...")
    history = memory.get_messages(sid)
    out = expand_follow_up("Which of those two uses hotter water?", history)
    assert "coffee and tea" in out and "hotter water" in out
    assert expand_follow_up("What is the revenue for Q1?", history) == "What is the revenue for Q1?"
    assert expand_follow_up("Summarize it", []) == "Summarize it"


def test_history_returns_newest_messages(tmp_path):
    memory = MemoryStore(tmp_path / "m.db")
    sid = memory.new_session()
    for i in range(10):
        memory.append_message(sid, "user", str(i))
    assert [m.content for m in memory.get_messages(sid, limit=3)] == ["7", "8", "9"]


@pytest.mark.asyncio
async def test_blank_report_falls_back_to_analysis():
    class _Blank:
        async def complete(self, *args, **kwargs):
            return "", {}

    text, _ = await ReportAgent(_Blank()).draft_report("q", "the analysis", [])
    assert text == "the analysis"
