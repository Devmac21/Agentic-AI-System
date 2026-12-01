from retrieval.hybrid import HybridRetriever
from retrieval.multi_doc import (
    detect_cross_document_query,
    round_robin_by_document,
)
from retrieval.models import DocumentChunk, RetrievedPassage


def test_detect_comparison_phrases():
    assert detect_cross_document_query(
        "Compare how professionalism is communicated across all three documents."
    )
    assert detect_cross_document_query("Contrast A and B across each document")
    assert detect_cross_document_query(
        "Do these two PDFs have similarities? Cite both documents."
    )
    assert detect_cross_document_query(
        "Are NAS_Nov18_RSI_1page.pdf and NAS_HMM_project.pdf similar?"
    )
    assert detect_cross_document_query("What overlap exists between the two files?")
    assert not detect_cross_document_query("What is the revenue number for Q1?")


def test_hybrid_allowed_document_id_in():
    ch = DocumentChunk(
        id="a1", text="a1", source_uri="u1", document_id="uber", metadata={}
    )
    assert HybridRetriever._allowed(ch, {"document_id__in": ["uber", "x"]})
    assert not HybridRetriever._allowed(ch, {"document_id__in": ["x"]})
    assert HybridRetriever._allowed(ch, {"document_id": "uber"})
    assert not HybridRetriever._allowed(ch, {"document_id": "other"})


def test_round_robin_interleaves_documents():
    d1 = DocumentChunk(
        id="a1", text="a1", source_uri="u1", document_id="uber", metadata={"title": "Uber"}
    )
    d2 = DocumentChunk(
        id="b1", text="b1", source_uri="u2", document_id="mag", metadata={"title": "Mag"}
    )
    p1 = RetrievedPassage(chunk=d1, rrf_score=1.0)
    p2 = RetrievedPassage(chunk=d1, rrf_score=0.9)
    p3 = RetrievedPassage(chunk=d2, rrf_score=0.5)
    p4 = RetrievedPassage(chunk=d2, rrf_score=0.4)
    out = round_robin_by_document([p1, p2, p3, p4], max_chunks=4)
    # First slot from uber, then mag, then uber, then mag
    assert out[0].chunk.document_id == "uber"
    assert out[1].chunk.document_id == "mag"
